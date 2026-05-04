"""Image fusion quality metrics.

Implements standard evaluation metrics for image fusion:
- EN (Entropy): Information content
- SD (Standard Deviation): Contrast
- AG (Average Gradient): Sharpness
- MI (Mutual Information): Source information preservation
- SSIM: Structural similarity
- VIF: Visual information fidelity
"""

import numpy as np
from scipy import stats
from skimage.metrics import structural_similarity


def _to_numpy(img):
    """Convert torch tensor to numpy array."""
    import torch
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    if img.ndim == 3 and img.shape[0] == 1:
        img = img.squeeze(0)
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    return img


def entropy(img):
    """Compute entropy of an image.

    Args:
        img: Grayscale image (numpy array, uint8)

    Returns:
        Entropy value
    """
    img = _to_numpy(img)
    hist = np.histogram(img, bins=256, range=(0, 256))[0]
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return -np.sum(hist * np.log2(hist))


def standard_deviation(img):
    """Compute standard deviation of an image.

    Args:
        img: Grayscale image (numpy array)

    Returns:
        Standard deviation value
    """
    img = _to_numpy(img).astype(np.float64)
    return np.std(img)


def average_gradient(img):
    """Compute average gradient (sharpness measure).

    Args:
        img: Grayscale image (numpy array)

    Returns:
        Average gradient value
    """
    img = _to_numpy(img).astype(np.float64)
    gx = np.diff(img, axis=1)
    gy = np.diff(img, axis=0)
    grad = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    return np.mean(grad)


def mutual_information(img1, img2, fused):
    """Compute mutual information between fused and source images.

    MI = MI(fused, img1) + MI(fused, img2)

    Args:
        img1: First source image
        img2: Second source image
        fused: Fused image

    Returns:
        Total mutual information
    """
    img1 = _to_numpy(img1).flatten()
    img2 = _to_numpy(img2).flatten()
    fused = _to_numpy(fused).flatten()

    def _mi(x, y):
        hist_2d, _, _ = np.histogram2d(x, y, bins=256, range=[[0, 256], [0, 256]])
        pxy = hist_2d / hist_2d.sum()
        px = pxy.sum(axis=1)
        py = pxy.sum(axis=0)
        px_py = px[:, None] * py[None, :]
        nzs = pxy > 0
        return np.sum(pxy[nzs] * np.log(pxy[nzs] / px_py[nzs]))

    return _mi(fused, img1) + _mi(fused, img2)


def ssim_metric(img1, img2, fused):
    """Compute SSIM between fused and source images.

    Args:
        img1: First source image
        img2: Second source image
        fused: Fused image

    Returns:
        Average SSIM
    """
    img1 = _to_numpy(img1)
    img2 = _to_numpy(img2)
    fused = _to_numpy(fused)

    ssim1 = structural_similarity(fused, img1, data_range=255)
    ssim2 = structural_similarity(fused, img2, data_range=255)

    return (ssim1 + ssim2) / 2


def vif_metric(img1, img2, fused):
    """Compute Visual Information Fidelity (simplified version).

    Args:
        img1: First source image
        img2: Second source image
        fused: Fused image

    Returns:
        Average VIF score
    """
    img1 = _to_numpy(img1).astype(np.float64)
    img2 = _to_numpy(img2).astype(np.float64)
    fused = _to_numpy(fused).astype(np.float64)

    def _vif_single(source, fused):
        sigma_s = np.std(source)
        sigma_f = np.std(fused)
        mu_s = np.mean(source)
        mu_f = np.mean(fused)

        cov = np.mean((source - mu_s) * (fused - mu_f))
        corr = cov / (sigma_s * sigma_f + 1e-10)

        numerator = (sigma_f ** 2) * (corr ** 2)
        denominator = sigma_s ** 2 + sigma_f ** 2 - 2 * sigma_f * sigma_s * corr + 1e-10

        return numerator / denominator

    vif1 = _vif_single(img1, fused)
    vif2 = _vif_single(img2, fused)

    return (vif1 + vif2) / 2


def compute_metrics(img1, img2, fused, metrics=None):
    """Compute all fusion quality metrics.

    Args:
        img1: First source image (visible)
        img2: Second source image (infrared)
        fused: Fused image
        metrics: List of metric names to compute (None = all)

    Returns:
        Dictionary of metric name -> value
    """
    if metrics is None:
        metrics = ['en', 'sd', 'ag', 'mi', 'ssim', 'vif']

    metric_funcs = {
        'en': lambda: entropy(fused),
        'sd': lambda: standard_deviation(fused),
        'ag': lambda: average_gradient(fused),
        'mi': lambda: mutual_information(img1, img2, fused),
        'ssim': lambda: ssim_metric(img1, img2, fused),
        'vif': lambda: vif_metric(img1, img2, fused),
    }

    results = {}
    for name in metrics:
        if name in metric_funcs:
            results[name.upper()] = metric_funcs[name]()

    return results


def compute_all_metrics(img1, img2, fused):
    """Compute all available metrics."""
    return compute_metrics(img1, img2, fused)
