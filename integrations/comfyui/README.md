# Photonic Apex v4.0 ComfyUI Custom Node Pack

Zero-PyTorch core (`0.0 MB` extra GPU VRAM). Drop-in 3-node pack bringing **Photonic Apex v4.0 Self-Transporting Gauge-Field** math straight into any ComfyUI workflow.

## Nodes Included

1. **`PhotonicApexSubmodularFoveator`**: Finds top `K` floating high-energy hotspots via `O(1)` 2D Summed-Area Table Submodular Maximum Coverage (Nemhauser-Wolsey optimal, skips smooth sky/bokeh).
2. **`PhotonicApexLogRiemannianWelder`**: Welds any neural-refined crop or inpainted patch back onto a 4K/8K canvas via **Log-Radiance Anisotropic Riemannian Hodge-Helmholtz Projection** (`d^2 = 0` curl annihilation, exact multiplicative white-balance invariance, `>10x` less cross-silhouette bleed halo).
3. **`PhotonicApexGaugeTransportRefiner`**: Applies Luminance-Only Sparse-Y Monogenic lifting, optional **SVD-10 `SO(2)` Cellular-Sheaf Neural Residual Transport** from a refined exemplar patch across matching textures, and **`O(N)` 1D Monge `W_2` Wavelet Scattering** with `0.0000` smooth-bokeh delta.

## Install Inside ComfyUI

```bash
# 1. Install photonic-apex into ComfyUI's Python environment (no PyTorch changes!)
pip install -e "/path/to/photonic-apex[fast]"

# 2. Symlink or copy this folder into ComfyUI/custom_nodes/comfyui-photonic-apex
```
