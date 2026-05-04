"""Visualization utilities for image fusion results."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def to_display(img):
    """Convert image to displayable format."""
    import torch
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    if img.ndim == 3 and img.shape[0] == 1:
        img = img.squeeze(0)
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    return img


def plot_fusion_result(vis, ir, fused, title="", save_path=None, figsize=(15, 5)):
    """Plot source images and fusion result side by side.

    Args:
        vis: Visible light image
        ir: Infrared image
        fused: Fused image
        title: Plot title
        save_path: Path to save the figure
        figsize: Figure size
    """
    vis = to_display(vis)
    ir = to_display(ir)
    fused = to_display(fused)

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    axes[0].imshow(vis, cmap='gray')
    axes[0].set_title('Visible', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(ir, cmap='gray')
    axes[1].set_title('Infrared', fontsize=12)
    axes[1].axis('off')

    axes[2].imshow(fused, cmap='gray')
    axes[2].set_title('Fused', fontsize=12)
    axes[2].axis('off')

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_multi_method_comparison(vis, ir, results, save_path=None):
    """Plot comparison of multiple fusion methods.

    Args:
        vis: Visible light image
        ir: Infrared image
        results: Dict of {method_name: fused_image}
        save_path: Path to save the figure
    """
    vis = to_display(vis)
    ir = to_display(ir)

    n_methods = len(results)
    n_cols = n_methods + 2  # vis + ir + methods
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))

    axes[0].imshow(vis, cmap='gray')
    axes[0].set_title('Visible', fontsize=11)
    axes[0].axis('off')

    axes[1].imshow(ir, cmap='gray')
    axes[1].set_title('Infrared', fontsize=11)
    axes[1].axis('off')

    for i, (name, fused) in enumerate(results.items()):
        fused_display = to_display(fused)
        axes[i + 2].imshow(fused_display, cmap='gray')
        axes[i + 2].set_title(name, fontsize=11)
        axes[i + 2].axis('off')

    plt.suptitle('Multimodal Image Fusion Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_metrics_comparison(metrics_dict, save_path=None):
    """Plot bar chart comparing metrics across methods.

    Args:
        metrics_dict: Dict of {method_name: {metric_name: value}}
        save_path: Path to save the figure
    """
    methods = list(metrics_dict.keys())
    metric_names = list(metrics_dict[methods[0]].keys())
    n_metrics = len(metric_names)
    n_methods = len(methods)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 4))
    if n_metrics == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, n_methods))

    for i, metric in enumerate(metric_names):
        values = [metrics_dict[m][metric] for m in methods]
        bars = axes[i].bar(methods, values, color=colors, edgecolor='black', linewidth=0.5)
        axes[i].set_title(metric, fontsize=12, fontweight='bold')
        axes[i].tick_params(axis='x', rotation=45)

        for bar, val in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f'{val:.4f}', ha='center', va='bottom', fontsize=8)

    plt.suptitle('Fusion Quality Metrics Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_training_curves(losses, save_path=None):
    """Plot training loss curves.

    Args:
        losses: Dict of {loss_name: [values]}
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    for name, values in losses.items():
        ax.plot(values, label=name, linewidth=2)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
