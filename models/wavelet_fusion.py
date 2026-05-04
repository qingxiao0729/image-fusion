"""Wavelet-based image fusion using Discrete Wavelet Transform (DWT).

A traditional (non-learning) fusion method that decomposes images into
frequency subbands and fuses them using configurable rules.
"""

import numpy as np
import pywt
import torch


class WaveletFusion:
    """Discrete Wavelet Transform based image fusion.

    Args:
        wave: Wavelet family name (e.g., 'db4', 'haar', 'coif1')
        level: Decomposition level
        mode: Fusion rule for coefficients ('average', 'max', 'min')
    """

    def __init__(self, wave='db4', level=2, mode='average', **kwargs):
        self.wave = wave
        self.level = level
        self.mode = mode

    def _fuse_coefficients(self, coeff1, coeff2):
        """Fuse wavelet coefficients using the specified rule."""
        if self.mode == 'average':
            return (coeff1 + coeff2) / 2.0
        elif self.mode == 'max':
            return np.maximum(np.abs(coeff1), np.abs(coeff2)) * np.sign(coeff1)
        elif self.mode == 'min':
            return np.minimum(np.abs(coeff1), np.abs(coeff2)) * np.sign(coeff1)
        else:
            raise ValueError(f"Unknown fusion mode: {self.mode}")

    def _fuse_subbands(self, coeffs1, coeffs2):
        """Recursively fuse wavelet coefficient trees."""
        if isinstance(coeffs1, tuple) and len(coeffs1) == 2:
            # (approximation, detail) pair at a level
            cA1, cD1 = coeffs1
            cA2, cD2 = coeffs2

            if isinstance(cA1, tuple):
                fused_cA = self._fuse_subbands(cA1, cA2)
            else:
                fused_cA = self._fuse_coefficients(cA1, cA2)

            if isinstance(cD1, tuple):
                fused_cD = self._fuse_subbands(cD1, cD2)
            else:
                fused_cD = self._fuse_coefficients(cD1, cD2)

            return (fused_cA, fused_cD)

        elif isinstance(coeffs1, list):
            fused = []
            for c1, c2 in zip(coeffs1, coeffs2):
                if isinstance(c1, tuple):
                    fused.append(self._fuse_subbands(c1, c2))
                else:
                    fused.append(self._fuse_coefficients(c1, c2))
            return fused

        return self._fuse_coefficients(coeffs1, coeffs2)

    def fuse(self, img1, img2):
        """Fuse two images using DWT.

        Args:
            img1: First image (numpy array, float, [0, 1])
            img2: Second image (numpy array, float, [0, 1])

        Returns:
            Fused image (numpy array, float, [0, 1])
        """
        assert img1.shape == img2.shape, "Input images must have same shape"

        coeffs1 = pywt.wavedec2(img1, self.wave, level=self.level)
        coeffs2 = pywt.wavedec2(img2, self.wave, level=self.level)

        fused_coeffs = self._fuse_subbands(coeffs1, coeffs2)

        fused = pywt.waverec2(fused_coeffs, self.wave)

        fused = np.clip(fused, 0, 1)

        if fused.shape != img1.shape:
            fused = fused[:img1.shape[0], :img1.shape[1]]

        return fused

    def __call__(self, vis, ir):
        """Fuse visible and infrared images.

        Args:
            vis: Visible light image (torch.Tensor [1, H, W] or numpy array)
            ir: Infrared image (torch.Tensor [1, H, W] or numpy array)

        Returns:
            Fused image (same format as input)
        """
        is_tensor = isinstance(vis, torch.Tensor)

        if is_tensor:
            vis_np = vis.squeeze().cpu().numpy()
            ir_np = ir.squeeze().cpu().numpy()
        else:
            vis_np = vis.squeeze()
            ir_np = ir.squeeze()

        fused_np = self.fuse(vis_np, ir_np)

        if is_tensor:
            return torch.from_numpy(fused_np).unsqueeze(0).to(vis.device)
        return fused_np
