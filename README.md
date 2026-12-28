<p align="center">
  <img src="assets/banner.svg" alt="Photonic Apex v2.0: Dyadic 8K and Sparse 4K Photonic Diffusion + Optics Engine" width="100%"/>
</p>

<p align="center">
  <a href="paper/photonic_apex_paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper_v2.0-PDF_(5_Pages)-00f5c4?style=for-the-badge&labelColor=060d1e" alt="Technical Paper PDF"/></a>
  <a href="#live-bare-metal-8k-4k-and-2k-showcase-unretouched-z13-renders"><img src="https://img.shields.io/badge/Live_8K_Verified-33.4_MP_(7680x4352)-38bdf8?style=for-the-badge&labelColor=060d1e" alt="Live 8K Verified"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_PyTorch-0.0_MB_Python_VRAM-818cf8?style=for-the-badge&labelColor=060d1e" alt="Zero PyTorch"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_Pickle-.safetensors_%7C_.gguf_Only-fbbf24?style=for-the-badge&labelColor=060d1e" alt="Zero Pickle"/></a>
  <a href="skills/photonic-apex/SKILL.md"><img src="https://img.shields.io/badge/AI_Agent_Ready-SKILL.md-34d399?style=for-the-badge&labelColor=060d1e" alt="AI Agent Skill"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge&labelColor=060d1e" alt="MIT License"/></a>
</p>

**Photonic Apex v2.0** is a standalone, zero-PyTorch, zero-pickle local **1K / 2K / Sparse 4K / Dyadic 8K (33.4 MP) neural image studio and optical signal engine** that anyone can clone and drop into their workflow or AI agent stack in under 60 seconds.

Built on pure `NumPy` + `Pillow` (strictly **0.0 MB Python GPU VRAM**) in front of native C++ [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (Vulkan `KHR_coopmat`, CUDA, Metal, or CPU), `v2.0` cracks the 8K scaling wall via **Cartoon + Texture ($u + v$) Decomposition**: multi-threaded **Phase-Locked Riesz 8K Extrapolation** + **Self-Similar Wavelet Lift** across all `33.4 MP` on CPU (`0.0 px` edge phase shift, `41.7x` upper-octave harmonic gain, `0.0000` bokeh noise), paired with **Dyadic 60-Tile Quadtree Foveation** (**90.0%-100% 8K GPU compute saved**) and **Orthogonal 2-Octave Burt-Adelson Bandpass Zero-Seam Fusion** (**239.7x lower exposure drift** than raw RGB Hann) sealed by offline-verifiable SHA-256 receipts.

---

## Live Bare-Metal 8K, 4K, and 2K Showcase (Unretouched Z13 Renders)

Every picture below was rendered live on an **ASUS ROG Flow Z13** (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat` master-1299, Python GPU VRAM = `0.0 MB`), audited on CPU, and sealed in [`assets/showcase/showcase_manifest.json`](assets/showcase/showcase_manifest.json) (SHA-256 `5d1a41f7bb6816ef`).

### 1. Live Dyadic 8K Hero: Golden-Hour Alpine Portrait (`7680 x 4352`, 33.42 MP, `137.22 s` AC, 90.0% GPU Saved)

<p align="center">
  <img src="assets/showcase/apex_00_alpine_portrait_8k.webp" alt="Golden-Hour Alpine Portrait rendered live at 7680x4352 (33.42 MP) with Dyadic 8K Photonic Apex" width="100%"/>
</p>

#### Unscaled Native 1:1 Pixel Zoom Loupe (Straight Out of the 58.1 MB `7680 x 4352` 8K PNG)

<p align="center">
  <img src="assets/showcase/apex_00_alpine_8k_zoom_loupe.webp" alt="Native 1:1 unscaled pixel crops from the 7680x4352 8K Golden-Hour Alpine Portrait PNG showing eye and freckles, backlit hair and wool, and zero-seam skipped mountain bokeh" width="100%"/>
</p>

> **Golden-Hour Alpine Portrait (`apex_8k`, `7680 x 4352`, 33.42 MP, `137.22 s` warm AC):** Stage 1 Leica 85mm 1K lock (`21.26 s`) -> Stage 2 Vulkan `RealESRGAN_x4plus` 4x lift (`21.69 s`) -> Pre-8K `cinema_35mm` optics -> **8-Core Phase-Locked Riesz (`u`) + Wavelet Lift (`v`) across all `33.42 MP` in `6.11 s` (`0.0 MB` Python VRAM)** -> Dyadic Quadtree refined ONLY **6/60** micro-foveal Z-Image-6B tiles (`T23*, T26*, T42*, T47*, T52*, T57*`, **90.0% GPU compute saved**). Live Orthogonal Octave-2 Bandpass (`r = 6 px`): `low_freq_drift = 0.000329`, **`H1_seam = 0.0108`**, `seamless_verified = True`. CPU Critic: **`Q = 0.988`**, Sharpness **`0.981`**, Focal Sharpness **`1.000`**, Aliasing **`False`**, Native PNG SHA-256 `f7f6617279e47b03`.

#### Live Bare-Metal 8K Speed Ladder (`7680 x 4352`, 33.42 MP on ASUS ROG Flow Z13)

| 8K Preset | Architecture | Native Size | Measured Z13 Wall Time | 8K Tiles (GPU Saved) | Quality `Q` | Sharp / Focal | Seam `H1` | Aliasing |
|---|---|---:|---:|---|---:|---:|---:|---|
| **`--preset flash-8k` (AC)** | `4B Q4` (4st) + 8-Core Riesz (`u`) + Wavelet (`v`) | `7680 x 4352` | **`25.02 s`** (warm AC!) | **0 / 60 (100.0%)** | **0.902** | `0.797 / 0.975` | **`0.0000`** | `False` |
| **`--preset 8k` (AC Hero)** | `6B Q8` + `4x Neural` + 8-Core Riesz + `6/60` 6B Euler | `7680 x 4352` | **`137.22 s`** (warm AC) | **6 / 60 (90.0%)** | **0.988** | **`0.981 / 1.000`** | **`0.0108`** | `False` |
| **`--preset flash-8k` (18% DC)** | `4B Q4` + 8-Core Riesz (`u`) + Wavelet (`v`) on Battery | `7680 x 4352` | `106.83 s` (18% battery) | **0 / 60 (100.0%)** | **0.979** | `0.973 / 1.000` | **`0.0000`** | `False` |
| **`--preset turbo-8k` (18% DC)** | Asymmetric Dual-Hot `6B -> 4B Q4` (`2st euler`) | `7680 x 4352` | `230.14 s` (18% battery) | **4 / 60 (93.3%)** | **0.957** | `0.908 / 0.999` | **`0.0000`** | `False` |

---

### 2. Live Sparse 4K Hero (`3840 x 2176`, 5/15 Focal Tiles Refined, 66.7% GPU Saved)

<p align="center">
  <img src="assets/showcase/apex_01_photonic_observatory_4k.webp" alt="Photonic Observatory rendered live at 3840x2176 with Sparse 4K Photonic Apex" width="100%"/>
</p>

> **Photonic Observatory (`apex_4k` + `anamorphic` SPA-v3):** Native `3840 x 2176` UHD rendered via Stage 1 `960 x 544` lock (`res_2s` + `bong_tangent`), Stage 2 Vulkan `4x-UltraSharp` lift, Stage 3 **Sparse 4K refinement** (`46.43 s` for **5/15** focal tiles, skipping 10 smooth sky/fjord tiles, **66.7% GPU saved**, live `low_freq_drift = 0.00124`, `H1_seam = 0.0450`, `seamless_verified = True`), and Stage 4 Anamorphic SPA-v3 optics. CPU Critic: **`Q = 0.929`**, Focal Sharpness **`1.000`**, Visual Sheaf **`H1 = 0.2094`**, Aliasing **`False`**, Native SHA-256 `a233f7dcec1899cd`.

### 3. Live 2K Portrait & Macro Renders (Anisotropic Structure-Tensor SPA-v3)

<table>
  <tr>
    <td width="54%" align="center" valign="top">
      <img src="assets/showcase/apex_02_optical_engineer_2k.webp" alt="Optical Engineer 2K Portrait with SPA-v3" width="100%"/><br/>
      <strong>Optical Engineer Portrait (Live 2K + SPA-v3)</strong><br/>
      <code>2048 x 1536</code> | <code>67.98 s</code> | <code>cinema_35mm</code><br/>
      CPU Critic: <code>Q = 0.938</code> | Sharp <code>0.895</code> (Focal <code>0.983</code>) | Alias <code>False</code><br/>
      <em>Sharp iris catchlights &amp; skin texture alongside smooth zero-noise bokeh orbs.</em>
    </td>
    <td width="46%" align="center" valign="top">
      <img src="assets/showcase/apex_03_photonic_core_macro_2k.webp" alt="Sapphire Photonic Core 2K Macro" width="100%"/><br/>
      <strong>Sapphire Photonic Core (Live 2K Macro)</strong><br/>
      <code>2048 x 2048</code> | <code>82.15 s</code> | <code>studio_clean</code><br/>
      CPU Critic: <code>Q = 0.989</code> | Sharp <code>1.000</code> (Focal <code>1.000</code>) | Alias <code>False</code><br/>
      <em>Precision micro-etched copper waveguides &amp; quartz caustics on matte slate.</em>
    </td>
  </tr>
</table>

---

## Live Reproducible 8K & 4K Math Proofs (`0.0 MB` GPU VRAM, No Model Downloads)

Anyone can verify the 60-tile Dyadic 8K Quadtree, Phase-Locked Riesz edge extrapolation (`0.0 px` phase shift, `41.7x` upper-octave gain, `0.0000` bokeh delta), and Burt-Adelson exposure-drift cancellation (**220.5x** lower drift at 8K; **39.0x** at 4K) offline on **any CPU**:

```bash
papex bench-8k assets/showcase/apex_00_alpine_portrait_8k.webp \
  --width 7680 --height 4320 --max-focal-tiles 6 --exposure-offset 0.14 \
  --brief --out bench_8k.json --card-svg bench_8k_card.svg
```

Exact verbatim telemetry output from [`assets/showcase/apex_8k_bench_receipt.json`](assets/showcase/apex_8k_bench_receipt.json):

```text
photonic-apex bench-8k | assets/showcase/apex_00_alpine_portrait_8k.webp (7680x4320, 33.18 MP)
dyadic_quadtree_8k: 6/60 tiles refined (pruned 23 outside 4K canopy, GPU compute saved: 90.0%)
riesz_8k_extrapolation: phase_shift=0.0 px | upper_octave_gain=41.712x | bokeh_delta=0.0 | peak_strip=126.56 MB
octave2_bandpass: low_freq_drift=0.00013 vs raw_hann=0.028665 (220.5x lower) | H1_seam=0.063 (seamless=True)
total_cpu_ms=18508.6 | python_gpu_vram_mb=0.0
sha256: 362725a3bba158e2...
```

<p align="center">
  <img src="assets/showcase/apex_8k_quadtree_proof_card.svg" alt="Auto-generated Photonic Apex 60-Tile Dyadic 8K Quadtree Proof Card" width="100%"/>
</p>

| Controlled Offline Ablation (`+0.14` Tile Exposure Stress, `0.0 MB` VRAM) | Sparse 4K (`3840 x 2160`) | Dyadic 8K (`7680 x 4320`) | Verified Engineering Win |
|---|---:|---:|---|
| Tiles Refined / Total Grid | **5 / 15** (`66.7%` saved) | **6 / 60** (`90.0%` saved) | `23 / 60` 8K tiles pruned outside 4K parent canopy |
| Bandpass Drift vs. Raw RGB Hann | `0.00079` vs `0.03084` | **`0.00013`** vs `0.028665` | **39.0x** (4K) / **220.5x** (8K) lower drift |
| Visual Sheaf Boundary Seam (`H1_seam`) | `0.0351` (`True`) | `0.063` (`True`) | Seamless $C^1$ Hann border lock |
| Phase-Locked Riesz Shift / Steepening / Hi-Gain | N/A | **`0.0 px` / `1.6827x` / `41.712x`** | Exact zero phase shift & `0.0000` Gibbs overshoot |
| Smooth-Bokeh Noise Amplification | **`0.0000`** | **`0.0000`** | Exact smooth-bokeh protection ($C \to 0$) |
| Peak Streaming Strip / Active-ROI Buffer | Full 4K | **`126.56 MB`** / **`209.0 MB`** | 8-core CPU strips (`6.11 s` live for `33.42 MP`) |

<details>
<summary><strong>View Companion 4K Sparse Proof Card & Receipt (`papex bench-4k`, SHA <code>038663d3bb343e05</code>)</strong></summary>

<p align="center">
  <img src="assets/showcase/apex_4k_sparse_proof_card.svg" alt="Auto-generated Photonic Apex Sparse 4K Telemetry Proof Card" width="100%"/>
</p>

Verify both committed benchmark receipts offline:
```bash
papex verify-receipt assets/showcase/apex_8k_bench_receipt.json --brief
papex verify-receipt assets/showcase/apex_4k_bench_receipt.json --brief
papex verify-receipt assets/showcase/showcase_manifest.json --brief
```

</details>

---

## The Mathematical Crack + 5-Page MIT-Style Technical Paper

<p align="center">
  <img src="assets/dyadic-8k-math.svg" alt="How Photonic Apex Cracks 8K: Dyadic 60-Tile Quadtree, Phase-Locked Riesz Edges, and Orthogonal 2-Octave Bandpass" width="100%"/>
</p>

<p align="center">
  <img src="assets/sparse-tiling-math.svg" alt="Spectral-Deficit Sparse 4K, Burt-Adelson Bandpass Fusion, and Structure-Tensor SPA-v3" width="100%"/>
</p>

Read the complete 5-page human-readable `v2.0` mathematical monograph (plain-English intuition boxes before every derivation, five formal propositions, live 8K/4K/2K bare-metal tables, and 14 honest citations):

- **Typeset 5-Page PDF (`v2.0.0`):** [`paper/photonic_apex_paper.pdf`](paper/photonic_apex_paper.pdf)
- **Markdown + LaTeX Source:** [`paper/PHOTONIC_APEX_PAPER.md`](paper/PHOTONIC_APEX_PAPER.md)
- **Explicit Scope & Non-Claims:** [`docs/CLAIMS_AND_SCOPE.md`](docs/CLAIMS_AND_SCOPE.md)

---

## 60-Second Drop-In Quickstart

### 1. Clone and Install (Pure `NumPy` + `Pillow`, Zero PyTorch)

```bash
git clone https://github.com/jacksonjp0311-gif/photonic-apex.git
cd photonic-apex
pip install -e .
```

### 2. Run Offline Immediately (`0.0 MB` GPU VRAM, Zero Model Downloads Required)

```bash
# Audit your machine, GPU backend, binaries, and Zero-Pickle rules
papex doctor --brief

# Apply Anisotropic Structure-Tensor SPA-v3 + 35mm cinema optics to any PNG/JPG/WebP
papex refine my_photo.png --optics cinema_35mm --out-img my_photo_apex.png --brief

# Run the reproducible 8K Dyadic Quadtree + Phase-Locked Riesz benchmark & 60-tile SVG card
papex bench-8k my_photo.png --brief --out bench_8k.json --card-svg bench_8k.svg

# Run the reproducible 4K Sparse + Bandpass benchmark & 15-tile SVG card
papex bench-4k my_photo.png --brief --out bench_4k.json --card-svg bench_4k.svg

# Verify any saved JSON receipt offline against tampering
papex verify-receipt assets/showcase/apex_8k_bench_receipt.json --brief
```

### 3. Enable Full Local 1K / 2K / Sparse 4K / Dyadic 8K Generation

```bash
# Inspect all zero-pickle model packs (FLUX.2, Z-Image 6B, Qwen-Image 2.1, Wan 2.2, LTX-2.3, 4x-UltraSharp)
papex models --brief

# Download verified native stable-diffusion.cpp runtime (Vulkan / CUDA / Metal) + safe model packs
papex install --runtime
papex install --pack z_image_turbo_hero
papex install --pack flux2_klein_lite
papex install --pack neural_upscalers_vulkan

# Render live 8K (choose 8k Dual-Octave, turbo-8k Asymmetric Dual-Hot, or flash-8k Zero-Tile!)
papex render "Obsidian photonic citadel rising from a volcanic alpine fjord at twilight" \
  --preset turbo-8k --aspect 16:9 --optics anamorphic \
  --out-img citadel_8k.png --out citadel_8k.json --card-svg citadel_8k.svg --brief

# Or launch the standalone Futurist Computation Web Studio at http://127.0.0.1:8799
papex serve --port 8799
```

> **Zero-Redownload Interoperability:** On Windows machines that already have SymbioteOS Imagine models/binaries in `%LOCALAPPDATA%\SymbioteOS`, `photonic-apex` discovers them read-only automatically while writing its own outputs to `%LOCALAPPDATA%\PhotonicApex\media` and binding isolated ports (`18892` / `18893`). Override any path via `PHOTONIC_APEX_HOME`, `PHOTONIC_APEX_MODELS_DIR`, `PHOTONIC_APEX_BIN_DIR`, or `PHOTONIC_APEX_PORT`.

---

## Complete CLI Command Reference (`papex` / `photonic-apex`)

| Command | Python VRAM | What It Does |
|---|---:|---|
| `papex doctor [--brief]` | `0.0 MB` | Audits native `sd-server`/`sd-cli` binaries, backend, installed packs, and Zero-Pickle rules |
| `papex models [--brief]` | `0.0 MB` | Lists all supported zero-pickle `.safetensors` / `.gguf` packs and install status |
| `papex install --runtime \| --pack <id>` | `0.0 MB` | Downloads SHA-256-verified native `sd.cpp` binaries or zero-pickle model packs |
| `papex refine <image> [options]` | `0.0 MB` | Offline SPA-v2 + Anisotropic Structure-Tensor SPA-v3 + Cinema/Anamorphic/Leica/Macro optics |
| `papex bench-4k <image> [options]` | `0.0 MB` | Offline 4K Sparse Salience + Burt-Adelson Bandpass vs. Raw Hann + SPA-v3 proof & SVG card |
| `papex bench-8k <image> [options]` | `0.0 MB` | Offline 8K Dyadic 60-Tile Quadtree + Phase-Locked Riesz + Octave-2 Bandpass proof & SVG card |
| `papex render "<prompt>" --preset 1k\|2k\|4k\|8k\|turbo-8k\|flash-8k` | `0.0 MB`* | Native local 1K, 2K, 4K, or 8K (33.4 MP) synthesis via isolated `sd-server` with clean auto-shutdown |
| `papex serve [--host 127.0.0.1 --port 8799]` | `0.0 MB`* | Launches the standalone CSRF-protected Futurist Computation Web Studio UI |
| `papex verify-receipt <receipt.json>` | `0.0 MB` | Verifies canonical SHA-256 receipt integrity offline (`0` valid, `1` tampered) |

*\*Python remains at `0.0 MB` GPU VRAM; native C++ `sd-server` holds GPU memory exclusively during active neural rendering and releases it cleanly on exit unless `--keep-warm` is passed.*

---

## Drop-In Python API

```python
from photonic_apex import (
    apply_optics_image,
    benchmark_sparse_8k_math,
    phase_locked_riesz_extrapolate_8k_rgb,
    analyze_visual_rgb,
    load_rgb_f32,
    seal_receipt,
    generate_photonic_card_svg,
)

# 1. Pure-CPU Multi-Threaded Phase-Locked Riesz 8K Extrapolation + Wavelet Lift (0.0 MB VRAM)
rgb = load_rgb_f32("input_4k.png")
extrap_rgb, riesz_meta = phase_locked_riesz_extrapolate_8k_rgb(rgb, strength=0.28, wavelet_texture_strength=0.16)

# 2. Pure-CPU Anisotropic Structure-Tensor SPA-v3 + 35mm Cinema Optics
optics_meta = apply_optics_image("input_4k.png", "output_apex.png", preset="cinema_35mm", seed=42)

# 3. Reproducible 8K Dyadic 60-Tile Quadtree + Bandpass Proof + Sealed Receipt + SVG Card
receipt_8k = seal_receipt(benchmark_sparse_8k_math("input_4k.png", target_width=7680, target_height=4320))
svg_60tile = generate_photonic_card_svg(receipt_8k)
```

---

## Drop-In AI Agent Tooling (`SKILL.md`)

`photonic-apex` ships with [`skills/photonic-apex/SKILL.md`](skills/photonic-apex/SKILL.md) ready for **Antigravity, Claude Code, Codex, Cursor, and OpenClaw**:
- Every command supports `--brief` for crisp, low-token structured output.
- Every output supports `--out <receipt.json>` (canonical SHA-256 seal) and `--card-svg <card.svg>` (visual 15-tile 4K or 60-tile 8K proof card).
- Agents can call `papex doctor --brief` to discover hardware, `papex bench-8k` / `papex refine` offline on any CPU, `papex render --preset turbo-8k` when weights are installed, and `papex verify-receipt` before quoting any metric.

---

## Architecture & Directory Map

<p align="center">
  <img src="assets/architecture.svg" alt="Photonic Apex v2.0 End-to-End Architecture" width="100%"/>
</p>

```text
photonic-apex/
├── assets/
│   ├── banner.svg                            # Futurist Computation v2.0 8K hero graphic
│   ├── architecture.svg                      # 4-stage modular 1K/2K/4K/8K architecture diagram
│   ├── dyadic-8k-math.svg                    # 8K Cartoon+Texture (u+v), Riesz & Quadtree schematic
│   ├── sparse-tiling-math.svg                # 4K Sparse Salience, Bandpass & SPA-v3 schematic
│   └── showcase/
│       ├── apex_00_alpine_portrait_8k.webp       # Live Z13 Dyadic 8K Hero (7680x4352, 33.42 MP)
│       ├── apex_00_alpine_8k_zoom_loupe.webp     # Native 1:1 unscaled pixel crops from 8K PNG
│       ├── apex_01_photonic_observatory_4k.webp  # Live Z13 Sparse 4K render (3840x2176)
│       ├── apex_02_optical_engineer_2k.webp      # Live Z13 2K portrait + SPA-v3 (2048x1536)
│       ├── apex_03_photonic_core_macro_2k.webp   # Live Z13 2K macro studio render (2048x2048)
│       ├── apex_8k_quadtree_proof_card.svg       # Auto-rendered 60-tile 8K Quadtree telemetry card
│       ├── apex_8k_bench_receipt.json            # SHA-256-sealed 8K benchmark receipt
│       ├── apex_4k_sparse_proof_card.svg         # Auto-rendered 15-tile 4K salience telemetry card
│       ├── apex_4k_bench_receipt.json            # SHA-256-sealed 4K benchmark receipt
│       └── showcase_manifest.json                # SHA-256-sealed manifest of all 8K/4K/2K runs
├── docs/
│   └── CLAIMS_AND_SCOPE.md                   # Verified capabilities, honest non-claims, security law
├── paper/
│   ├── PHOTONIC_APEX_PAPER.md                # Human-readable v2.0 MIT-style mathematical monograph
│   └── photonic_apex_paper.pdf               # Typeset 5-page publication PDF (v2.0.0)
├── skills/
│   └── photonic-apex/
│       └── SKILL.md                          # Drop-in AI agent skill guide
├── src/photonic_apex/
│   ├── __init__.py                           # Public v2.0.0 package exports
│   ├── __main__.py                           # `python -m photonic_apex` entrypoint
│   ├── cli.py                                # Unified CLI (`papex` / `photonic-apex`)
│   ├── apex_8k.py                            # 8K Dyadic Quadtree, MT Phase-Locked Riesz, Wavelet Lift & Octave-2 Bandpass
│   ├── canvasdrift.py                        # 4K Spectral-Deficit Sparse Tiling, Burt-Adelson Bandpass & bench-4k
│   ├── optics.py                             # Anisotropic Structure-Tensor SPA-v3, SPA-v2, film optics
│   ├── visual_critic.py                      # 2D FFT sharpness, Visual Sheaf H1, Nyquist aliasing detector
│   ├── visual_semantic_critic.py             # Texture, subject focus, dynamic range, perceptual aesthetics
│   ├── feynman_kac.py                        # Training-free Feynman-Kac SMC Golden-Noise curvature steerer
│   ├── router.py                             # Adaptive intent router (1K/2K/4K/8K/Edit/Video + optics)
│   ├── arbiter.py                            # Mutex-guarded Dual-Hot Vulkan/CUDA/Metal sd-server arbiter
│   ├── pipeline.py                           # End-to-end ImagineEngine orchestrator (1K/2K/4K/8K/turbo-8k/flash-8k)
│   ├── models.py                             # Cross-platform Zero-Pickle registry & SHA-256 downloader
│   ├── security.py                           # Zero-Pickle Weight Law, path jail, Win32 silent job objects
│   ├── visual_bandit.py                      # Contextual bandit & hyperparameter telemetry learner
│   ├── receipts.py                           # Canonical SHA-256 sealing, verification, --brief, 4K/8K SVG cards
│   ├── http_api.py                           # Standalone & embeddable HTTP/SSE API routes
│   ├── dgl_graphs/                           # Declarative diffusion graph presets
│   └── web/                                  # Standalone Futurist Computation Web Studio (studio.css/js)
├── tests/
│   ├── test_photonic_apex_8k_math.py         # Phase-locked Riesz, strip parity, 60-tile Quadtree, Octave-2 Bandpass, wire contract
│   ├── test_photonic_apex_4k_math.py         # Sparse 4K salience, Bandpass drift, SPA-v3 bokeh invariance, Hann C1
│   ├── test_optics_and_critic.py             # All optical presets, float32/uint8 critic parity, aliasing, FK-SMC
│   ├── test_security_and_models.py           # Zero-Pickle rejection, path traversal jail, env root override
│   └── test_cli_and_receipts.py              # CLI end-to-end, SVG cards, receipt tamper detection, repo hygiene
├── pyproject.toml                            # Pure NumPy + Pillow packaging (v2.0.0, MIT)
├── LICENSE                                   # MIT License
└── README.md
```

---

## Running the Pure-CPU Verification Suite (`0.0 MB` VRAM)

All 19 mathematical invariant, 8K wire-contract, security-boundary, CLI, SVG, and SHA-256 tamper tests run on pure CPU in ~8 seconds with zero model downloads:

```bash
# PowerShell (Windows, Exclusive-GPU safe)
$env:HIP_VISIBLE_DEVICES='-1'; $env:CUDA_VISIBLE_DEVICES='-1'; $env:ROCR_VISIBLE_DEVICES='-1'
pytest -v

# Bash (Linux / macOS)
HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 pytest -v
```

---

## Attribution & License

Photonic Apex v2.0 builds openly on classical and modern signal processing and open-source native inference:
- **Burt & Adelson (1983)** for multiresolution Laplacian bandpass splines.
- **Field (1987)** for natural $1/f^\beta$ spatial-frequency image statistics.
- **Förstner & Gülch (1987)** and **Weickert (1998)** for 2D structure-tensor coherence analysis.
- **Morrone & Owens (1987)**, **Felsberg & Sommer (2001)**, and **Osher & Rudin (1990)** for cross-scale phase congruency, monogenic orientation, and shock-harmonic edge steepening.
- **Mallat (1989)**, **Heeger & Bergen (1995)**, **Portilla & Simoncelli (2000)**, and **Meyer (2001)** for dyadic wavelets, octave texture self-similarity, and Cartoon + Texture ($u + v$) decomposition.
- **Liu et al. (ICLR 2023)** and **Singhal et al. (ICML 2025)** for rectified-flow straightness and Feynman-Kac inference-time steering.
- **[`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp)** for pure C/C++ Vulkan, CUDA, Metal, and CPU diffusion execution.

Released under the **[MIT License](LICENSE)** by James Jackson.
