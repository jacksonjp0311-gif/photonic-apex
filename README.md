<p align="center">
  <img src="assets/banner.svg" alt="Photonic Apex: Sparse 4K Photonic Diffusion and Structure-Tensor Optics Engine" width="100%"/>
</p>

<p align="center">
  <a href="paper/photonic_apex_paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper-PDF_(5_Pages)-00f5c4?style=for-the-badge&labelColor=060d1e" alt="Technical Paper PDF"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_PyTorch-0.0_MB_Python_VRAM-38bdf8?style=for-the-badge&labelColor=060d1e" alt="Zero PyTorch"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_Pickle-.safetensors_%7C_.gguf_Only-818cf8?style=for-the-badge&labelColor=060d1e" alt="Zero Pickle"/></a>
  <a href="skills/photonic-apex/SKILL.md"><img src="https://img.shields.io/badge/AI_Agent_Ready-SKILL.md-fbbf24?style=for-the-badge&labelColor=060d1e" alt="AI Agent Skill"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge&labelColor=060d1e" alt="MIT License"/></a>
</p>

**Photonic Apex** is a standalone, zero-PyTorch, zero-pickle local **1K / 2K / Sparse 4K neural image studio and optical signal engine** that anyone can clone and drop into their workflow or AI agent stack in under 60 seconds.

Built on pure `NumPy` + `Pillow` (strictly **0.0 MB Python GPU VRAM**) paired with native C++ [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (Vulkan `KHR_coopmat`, CUDA, Metal, or CPU), it combines **Spectral-Deficit Sparse 4K Tiling**, **Burt-Adelson Laplacian-Pyramid Bandpass Zero-Seam Fusion**, **Anisotropic Structure-Tensor SPA-v3 Optics**, **Visual Sheaf $H^1$ & Nyquist Aliasing Auditing**, **Feynman-Kac SMC Steering**, and **offline-verifiable SHA-256 receipts** inside one clean CLI, Python API, and standalone Web Studio.

---

## Live Bare-Metal Showcase (Unretouched Z13 Renders)

Every image below was rendered live on an **ASUS ROG Flow Z13** (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat` master-1299, `Z-Image-Turbo 6B Q8_0`, Python GPU VRAM = `0.0 MB`), audited on CPU, and sealed in [`assets/showcase/showcase_manifest.json`](assets/showcase/showcase_manifest.json) (manifest SHA-256 `cc6cdf5b7db20cbe`).

### 1. Live Sparse 4K Hero (`3840 x 2176`, 5/15 Focal Tiles Refined, 66.7% GPU Compute Saved)

<p align="center">
  <img src="assets/showcase/apex_01_photonic_observatory_4k.webp" alt="Photonic Observatory rendered live at 3840x2176 with Sparse 4K Photonic Apex" width="100%"/>
</p>

> **Photonic Observatory (`apex_4k` + `anamorphic` SPA-v3):** Native `3840 x 2176` UHD rendered via Stage 1 `960 x 544` lock (`res_2s` + `bong_tangent`), Stage 2 Vulkan `4x-UltraSharp` lift, Stage 3 **Sparse 4K refinement** (`46.43 s` for **5/15** focal tiles, skipping 10 smooth sky/fjord tiles, **66.7% GPU saved**, live `low_freq_drift = 0.00124`, `H1_seam = 0.0450`, `seamless_verified = True`), and Stage 4 Anamorphic SPA-v3 optics. CPU Critic: **`Q = 0.929`**, Focal Sharpness **`1.000`**, Visual Sheaf **`H1 = 0.2094`**, Nyquist Aliasing **`False`**, Native SHA-256 `a233f7dcec1899cd`.

### 2. Live 2K Portrait & Macro Renders (Anisotropic Structure-Tensor SPA-v3)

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

<details>
<summary><strong>Full Verified Telemetry Table (All 3 Live Bare-Metal Renders)</strong></summary>

| Render | Route Profile | Native Size | Wall Time | Quality `Q` | Sharp / Focal | Visual Sheaf `H1` | Nyquist Aliasing | Native PNG SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Photonic Observatory** | `apex_4k` (Sparse 4K) | `3840 x 2176` | `134.72 s`* | **0.929** | `0.852 / 1.000` | `0.2094` | `False` (`2.72`) | `a233f7dcec1899cd...` |
| **Optical Engineer Portrait** | `apex_hero_2k` | `2048 x 1536` | `67.98 s` | **0.938** | `0.895 / 0.983` | `0.3050` | `False` (`1.37`) | `c7ef4c29a079de54...` |
| **Sapphire Photonic Core** | `apex_hero_2k` | `2048 x 2048` | `82.15 s` | **0.989** | `1.000 / 1.000` | `0.2000` | `False` (`3.55`) | `9a97ef76a4c01176...` |

*Shot 1 (`134.72 s`) includes cold Vulkan daemon startup; Stage 3 Sparse 4K tile refinement itself took `46.43 s` across 5/15 tiles. Verify the committed manifest offline with `papex verify-receipt assets/showcase/showcase_manifest.json --brief`.*

</details>

---

## Live Reproducible 4K Math Proof (`papex bench-4k`, 0.0 MB VRAM)

Anyone can reproduce the Sparse 4K tile selection, Burt-Adelson exposure-drift cancellation, and SPA-v3 smooth-bokeh invariance test offline on **any CPU** without downloading any model weights:

```bash
papex bench-4k assets/showcase/apex_01_photonic_observatory_4k.webp \
  --width 3840 --height 2160 --max-focal-tiles 5 --exposure-offset 0.14 \
  --brief --out bench_4k.json --card-svg bench_4k_card.svg
```

Exact verbatim telemetry output from [`assets/showcase/apex_4k_bench_receipt.json`](assets/showcase/apex_4k_bench_receipt.json):

```text
photonic-apex bench-4k | assets/showcase/apex_01_photonic_observatory_4k.webp (3840x2160)
sparse_tiling: 5/15 tiles refined (skipped 10 bokeh tiles, GPU compute saved: 66.7%)
laplacian_bandpass: low_freq_drift=0.00079 vs raw_hann=0.03084 | H1_seam=0.0351 (seamless=True)
spa_v3_anisotropic: edge_gain=1.0078x | bokeh_delta=0.0 | cpu_ms=5259.2
sha256: 038663d3bb343e05...
```

<p align="center">
  <img src="assets/showcase/apex_4k_sparse_proof_card.svg" alt="Auto-generated Photonic Apex Sparse 4K Telemetry Proof Card" width="100%"/>
</p>

| Controlled 4K Ablation (`3840 x 2160`, `+0.14` Tile Exposure Stress) | Photonic Apex | Raw RGB Hann | Verified Result |
|---|---:|---:|---|
| 4K Tiles Refined / Total | **5 / 15** (`T6*, T7*, T11*, T12*, T13*`) | `15 / 15` | **66.7% GPU compute saved** (10 smooth sky/mist tiles skipped) |
| Low-Frequency Exposure Drift (`mean |L_out - L_base|`) | **0.00079** | `0.03084` | **39.0x lower photometric drift** (DC offset cancels algebraically) |
| Visual Sheaf Boundary Seam Energy (`H1_seam`) | **0.0351** | Visible step | `seamless_verified = True` ($C^1$ Hann border vanishing) |
| SPA-v3 Smooth-Bokeh Noise Amplification | **0.0000** | Global noise lift | Exact smooth-region protection via structure-tensor coherence $C \to 0$ |
| Python Host GPU VRAM Usage | **0.0 MB** | PyTorch ~1-4 GB | Zero PyTorch, zero CUDA/ROCm context in Python |

---

## Three Mathematical Primitives + MIT-Style Technical Paper

<p align="center">
  <img src="assets/sparse-tiling-math.svg" alt="Spectral-Deficit Sparse 4K, Burt-Adelson Bandpass Fusion, and Structure-Tensor SPA-v3" width="100%"/>
</p>

Read the complete 5-page human-readable mathematical monograph (with plain-English intuition boxes before every derivation, four formal propositions, live Z13 tables, and classical citations to Burt & Adelson 1983, Field 1987, Förstner & Gülch 1987, Weickert 1998, and Singhal et al. ICML 2025):

- **Typeset 5-Page PDF:** [`paper/photonic_apex_paper.pdf`](paper/photonic_apex_paper.pdf)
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

### 2. Run Offline Immediately (0 MB GPU VRAM, Zero Model Downloads Required)

```bash
# Audit your machine, GPU backend, binaries, and Zero-Pickle rules
papex doctor --brief

# Apply Anisotropic Structure-Tensor SPA-v3 + 35mm cinema optics to any PNG/JPG/WebP
papex refine my_photo.png --optics cinema_35mm --out-img my_photo_apex.png --brief

# Run the reproducible Sparse 4K + Bandpass vs. Raw Hann benchmark & generate an SVG proof card
papex bench-4k my_photo.png --brief --out receipt.json --card-svg proof_card.svg

# Verify any saved JSON receipt offline against tampering
papex verify-receipt assets/showcase/apex_4k_bench_receipt.json --brief
```

### 3. Enable Full Local 1K / 2K / Sparse 4K Neural Generation

```bash
# Inspect all zero-pickle model packs (FLUX.2, Z-Image 6B, Qwen-Image 2.1, Wan 2.2, LTX-2.3, Real-ESRGAN/4x-UltraSharp)
papex models --brief

# Download verified native stable-diffusion.cpp runtime (Vulkan / CUDA / Metal) + zero-pickle model pack
papex install --runtime
papex install --pack z_image_turbo_hero
papex install --pack neural_upscalers_vulkan

# Render a live Sparse 4K image with SHA-256 receipt and SVG telemetry card
papex render "Obsidian photonic observatory over an alpine fjord at blue hour" \
  --preset 4k --aspect 16:9 --optics anamorphic \
  --out-img observatory_4k.png --out observatory_4k.json --card-svg observatory_4k.svg --brief

# Or launch the standalone Futurist Computation Web Studio at http://127.0.0.1:8799
papex serve --port 8799
```

> **Zero-Redownload Interoperability:** On Windows machines that already have SymbioteOS Imagine models/binaries in `%LOCALAPPDATA%\SymbioteOS`, `photonic-apex` discovers them automatically read-only while storing its own outputs in `%LOCALAPPDATA%\PhotonicApex\media` and binding isolated ports (`18892` / `18893`) so running side-by-side never collides. Override any path via `PHOTONIC_APEX_HOME`, `PHOTONIC_APEX_MODELS_DIR`, `PHOTONIC_APEX_BIN_DIR`, or `PHOTONIC_APEX_PORT`.

---

## Complete CLI Command Reference (`papex` / `photonic-apex`)

| Command | GPU VRAM (Python) | What It Does |
|---|---:|---|
| `papex doctor [--brief]` | `0.0 MB` | Audits native `sd-server`/`sd-cli` binaries, backend, installed packs, and Zero-Pickle enforcement |
| `papex models [--brief]` | `0.0 MB` | Lists all supported zero-pickle `.safetensors` / `.gguf` packs and local install status |
| `papex install --runtime \| --pack <id>` | `0.0 MB` | Downloads SHA-256-verified native `sd.cpp` binaries or zero-pickle model packs |
| `papex refine <image> [options]` | `0.0 MB` | Offline SPA-v2 + Anisotropic Structure-Tensor SPA-v3 + Cinema/Anamorphic/Leica/Macro film optics |
| `papex bench-4k <image> [options]` | `0.0 MB` | Runs reproducible 4K Sparse Salience + Burt-Adelson Bandpass vs. Raw Hann + SPA-v3 benchmark + SVG card |
| `papex render "<prompt>" --preset 1k\|2k\|4k` | `0.0 MB`* | Full native local 1K, 2K, or Sparse 4K render via isolated `sd-server` with automatic clean shutdown |
| `papex serve [--host 127.0.0.1 --port 8799]` | `0.0 MB`* | Launches the standalone CSRF-protected Futurist Computation Web Studio UI |
| `papex verify-receipt <receipt.json>` | `0.0 MB` | Verifies canonical SHA-256 receipt integrity offline (exit code `0` valid, `1` tampered) |

*\*Python remains at `0.0 MB` GPU VRAM; native C++ `sd-server` holds GPU memory exclusively during active neural rendering and releases it on exit unless `--keep-warm` is passed.*

---

## Drop-In Python API

```python
from photonic_apex import (
    apply_optics_image,
    benchmark_sparse_4k_math,
    analyze_visual_rgb,
    load_rgb_f32,
    seal_receipt,
    generate_photonic_card_svg,
)

# 1. Pure-CPU Anisotropic Structure-Tensor SPA-v3 + 35mm Cinema Optics (0.0 MB VRAM)
optics_meta = apply_optics_image("input.png", "output_apex.png", preset="cinema_35mm", seed=42)

# 2. Pure-CPU Visual Sheaf H1 + 2D FFT Sharpness Audit (< 15 ms)
critic = analyze_visual_rgb(load_rgb_f32("output_apex.png"))

# 3. Reproducible Sparse 4K + Bandpass vs. Raw Hann Benchmark + Sealed Receipt + SVG Card
receipt = seal_receipt(benchmark_sparse_4k_math("input.png", target_width=3840, target_height=2160))
svg_card = generate_photonic_card_svg(receipt)
```

---

## Drop-In AI Agent Tooling (`SKILL.md`)

`photonic-apex` ships with a first-class agent skill at [`skills/photonic-apex/SKILL.md`](skills/photonic-apex/SKILL.md) designed for **Antigravity, Claude Code, Codex, Cursor, and OpenClaw**:

- Every command supports `--brief` for crisp, low-token structured output that never floods an agent's context window.
- Every output supports `--out <receipt.json>` (canonical SHA-256 seal) and `--card-svg <card.svg>` (visual telemetry proof card).
- Agents can call `papex doctor --brief` first to check local capability, `papex refine` / `papex bench-4k` offline on any machine, `papex render --preset 4k` when native weights are present, and `papex verify-receipt` before making any quantitative claim.

---

## Architecture & Directory Map

<p align="center">
  <img src="assets/architecture.svg" alt="Photonic Apex End-to-End Architecture" width="100%"/>
</p>

```text
photonic-apex/
├── assets/
│   ├── banner.svg                            # Futurist Computation hero graphic
│   ├── architecture.svg                      # 4-stage modular system diagram
│   ├── sparse-tiling-math.svg                # Mathematical primitives schematic
│   └── showcase/
│       ├── apex_01_photonic_observatory_4k.webp  # Live Z13 Sparse 4K render (3840x2176)
│       ├── apex_02_optical_engineer_2k.webp      # Live Z13 2K portrait + SPA-v3 (2048x1536)
│       ├── apex_03_photonic_core_macro_2k.webp   # Live Z13 2K macro studio render (2048x2048)
│       ├── apex_4k_sparse_proof_card.svg         # Auto-rendered 4K tile salience telemetry card
│       ├── apex_4k_bench_receipt.json            # SHA-256-sealed 4K benchmark receipt
│       └── showcase_manifest.json                # SHA-256-sealed manifest of all 3 live renders
├── docs/
│   └── CLAIMS_AND_SCOPE.md                   # Verified capabilities, honest non-claims, security law
├── paper/
│   ├── PHOTONIC_APEX_PAPER.md                # Human-readable MIT-style mathematical monograph
│   └── photonic_apex_paper.pdf               # Typeset 5-page publication PDF
├── skills/
│   └── photonic-apex/
│       └── SKILL.md                          # Drop-in AI agent skill guide
├── src/photonic_apex/
│   ├── __init__.py                           # Public package exports
│   ├── __main__.py                           # `python -m photonic_apex` entrypoint
│   ├── cli.py                                # Unified CLI (`papex` / `photonic-apex`)
│   ├── canvasdrift.py                        # Spectral-Deficit Sparse 4K + Burt-Adelson Bandpass + bench-4k
│   ├── optics.py                             # Anisotropic Structure-Tensor SPA-v3, SPA-v2, film optics
│   ├── visual_critic.py                      # 2D FFT sharpness, Visual Sheaf H1, Nyquist aliasing detector
│   ├── visual_semantic_critic.py             # Texture, subject focus, dynamic range, perceptual aesthetics
│   ├── feynman_kac.py                        # Training-free Feynman-Kac SMC Golden-Noise curvature steerer
│   ├── router.py                             # Adaptive intent router (1K/2K/4K/Edit/Video + optics)
│   ├── arbiter.py                            # Mutex-guarded Dual-Hot Vulkan/CUDA/Metal sd-server arbiter
│   ├── pipeline.py                           # End-to-end ImagineEngine orchestrator (1K/2K/4K/Edit/Video)
│   ├── models.py                             # Cross-platform Zero-Pickle registry & SHA-256 downloader
│   ├── security.py                           # Zero-Pickle Weight Law, path jail, Win32 silent job objects
│   ├── visual_bandit.py                      # Contextual bandit & hyperparameter telemetry learner
│   ├── receipts.py                           # Canonical SHA-256 sealing, verification, --brief, SVG cards
│   ├── http_api.py                           # Standalone & embeddable HTTP/SSE API routes
│   ├── dgl_graphs/                           # Declarative diffusion graph presets
│   └── web/                                  # Standalone Futurist Computation Web Studio (studio.css/js)
├── tests/
│   ├── test_photonic_apex_4k_math.py         # Sparse 4K salience, Bandpass drift, SPA-v3 bokeh invariance, Hann C1
│   ├── test_optics_and_critic.py             # All optical presets, float32/uint8 critic parity, aliasing, FK-SMC
│   ├── test_security_and_models.py           # Zero-Pickle rejection, path traversal jail, env root override
│   └── test_cli_and_receipts.py              # CLI end-to-end, SVG cards, receipt tamper detection, repo hygiene
├── pyproject.toml                            # Pure NumPy + Pillow packaging (MIT)
├── LICENSE                                   # MIT License
└── README.md
```

---

## Running the Pure-CPU Verification Suite (0.0 MB VRAM)

Every core mathematical invariant, security boundary, CLI subcommand, SVG generator, and SHA-256 tamper check runs on pure CPU in ~6 seconds with zero model downloads:

```bash
# PowerShell (Windows, Exclusive-GPU safe)
$env:HIP_VISIBLE_DEVICES='-1'; $env:CUDA_VISIBLE_DEVICES='-1'; $env:ROCR_VISIBLE_DEVICES='-1'
pytest -v

# Bash (Linux / macOS)
HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 pytest -v
```

---

## Attribution & License

Photonic Apex builds openly on classical signal processing and open-source native inference:
- **Burt & Adelson (1983)** for multiresolution Laplacian bandpass splines.
- **Field (1987)** for natural $1/f^\beta$ spatial-frequency image statistics.
- **Förstner & Gülch (1987)** and **Weickert (1998)** for 2D structure-tensor coherence analysis.
- **Singhal et al. (ICML 2025)** for Feynman-Kac inference-time diffusion steering.
- **[`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp)** for pure C/C++ Vulkan, CUDA, Metal, and CPU diffusion execution.

Released under the **[MIT License](LICENSE)** by James Jackson.
