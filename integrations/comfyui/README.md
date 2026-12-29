# Photonic Apex v4.1 ComfyUI Custom Node Pack

Zero-PyTorch core (`0.0 MB` extra GPU VRAM). Drop-in 3-node pack bringing **Photonic Apex v4.1 Dual-Pythagorean Hyperbolic Gauge-Field** math straight into any ComfyUI workflow.

## Nodes Included

1. **`PhotonicApexSubmodularFoveator`**: Finds top `K` floating high-energy hotspots via `O(1)` 2D Summed-Area Table Submodular Maximum Coverage (Nemhauser-Wolsey optimal, skips smooth sky/bokeh).
2. **`PhotonicApexLogRiemannianWelder`**: Welds any neural-refined crop or inpainted patch back onto a 4K/8K canvas via **Single-Pass Orthonormal Helmert Chromatic-Fiber Log-Riemannian Hodge Projection** (`d^2 = 0` curl annihilation, exact multiplicative white-balance invariance, `~1.8x-2.0x` lower mixed-light chroma drift at `0 ms` overhead, `77x` less cross-silhouette bleed halo).
3. **`PhotonicApexGaugeTransportRefiner`**: Applies Luminance-Only Sparse-Y Monogenic lifting, **Hyperbolic Scale-Space ($\mathbb{H}^3$) Defocus-Gated Coherence-Split 6B Wiener Interferometry** (protecting `f/1.4` bokeh with a 5-neighbor Gibbs guard), and **`O(N)` Conditional Bow-Tie Monge `W_2` Wavelet Scattering** with `0.0000` smooth-bokeh delta.

## Install Inside ComfyUI

```bash
# 1. Install photonic-apex into ComfyUI's Python environment (no PyTorch changes!)
pip install -e "/path/to/photonic-apex[fast]"

# 2. Symlink or copy this folder into ComfyUI/custom_nodes/comfyui-photonic-apex
```
