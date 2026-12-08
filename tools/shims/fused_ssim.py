"""Pure-PyTorch stand-in for the `fused_ssim` CUDA extension.

The real package (rahul-goel/fused-ssim) must be compiled with an nvcc whose
major version matches PyTorch's CUDA (12.x). This machine has CUDA 13.3, so we
use this slower but equivalent implementation instead (11x11 Gaussian window,
sigma 1.5, same constants as the original).
"""

import torch
import torch.nn.functional as F

_C1 = 0.01 ** 2
_C2 = 0.03 ** 2
_WINDOW_CACHE = {}


def _window(channels, device, dtype):
    key = (channels, device, dtype)
    if key not in _WINDOW_CACHE:
        coords = torch.arange(11, dtype=dtype, device=device) - 5
        g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        w = (g[:, None] @ g[None, :]).expand(channels, 1, 11, 11).contiguous()
        _WINDOW_CACHE[key] = w
    return _WINDOW_CACHE[key]


def fused_ssim(img1, img2, padding="same", train=True):
    """SSIM between two image batches shaped [B, C, H, W] with values in [0, 1]."""
    c = img1.shape[1]
    w = _window(c, img1.device, img1.dtype)
    pad = 5 if padding == "same" else 0
    conv = lambda x: F.conv2d(x, w, padding=pad, groups=c)
    mu1, mu2 = conv(img1), conv(img2)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = conv(img1 * img1) - mu1_sq
    s2 = conv(img2 * img2) - mu2_sq
    s12 = conv(img1 * img2) - mu12
    ssim_map = ((2 * mu12 + _C1) * (2 * s12 + _C2)) / (
        (mu1_sq + mu2_sq + _C1) * (s1 + s2 + _C2)
    )
    return ssim_map.mean()
