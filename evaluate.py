"""Evaluation script for image fusion quality.

Usage:
    python evaluate.py --data_dir data/tno --methods wavelet
    python evaluate.py --data_dir data/tno --methods wavelet densefuse --checkpoints "" "ckpt.pth"
"""

import argparse
import os
import yaml
import torch
import numpy as np
import cv2
from tqdm import tqdm
from tabulate import tabulate

from data.dataset import FusionDataset
from models import get_model
from utils.metrics import compute_all_metrics
from utils.visualization import plot_multi_method_comparison, plot_metrics_comparison


def evaluate_method(model, dataset, device, method):
    """Evaluate a fusion method on the dataset."""
    all_metrics = []

    for i in tqdm(range(len(dataset)), desc=f"Evaluating {method}"):
        sample = dataset[i]
        vis = sample['vis']
        ir = sample['ir']

        if method == 'wavelet':
            vis_np = vis.squeeze().cpu().numpy()
            ir_np = ir.squeeze().cpu().numpy()
            fused = model.fuse(vis_np, ir_np)
        else:
            model = model.to(device)
            vis_in = vis.unsqueeze(0).to(device)
            ir_in = ir.unsqueeze(0).to(device)
            with torch.no_grad():
                fused = model(vis_in, ir_in).squeeze(0).cpu().numpy()

        vis_np = (vis.squeeze().numpy() * 255).astype(np.uint8)
        ir_np = (ir.squeeze().numpy() * 255).astype(np.uint8)
        fused_np = (fused.squeeze() * 255).clip(0, 255).astype(np.uint8)

        metrics = compute_all_metrics(vis_np, ir_np, fused_np)
        all_metrics.append(metrics)

    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in all_metrics])

    return avg_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate fusion methods")
    parser.add_argument("--data_dir", type=str, default="data/tno",
                        help="Dataset directory")
    parser.add_argument("--methods", nargs='+', default=["wavelet"],
                        help="Fusion methods to evaluate")
    parser.add_argument("--checkpoints", nargs='+', default=None,
                        help="Model checkpoints for each method")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Image size")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Config file")
    parser.add_argument("--output_dir", type=str, default="evaluation_results",
                        help="Output directory for results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    dataset = FusionDataset(args.data_dir, args.image_size, split='val', augment=False)
    print(f"Evaluating on {len(dataset)} image pairs")

    if args.checkpoints is None:
        args.checkpoints = [None] * len(args.methods)
    elif len(args.checkpoints) < len(args.methods):
        args.checkpoints.extend([None] * (len(args.methods) - len(args.checkpoints)))

    all_results = {}
    for method, checkpoint in zip(args.methods, args.checkpoints):
        print(f"\n{'='*50}")
        print(f"Method: {method}")
        print(f"{'='*50}")

        model_cfg = config['model'].get(method, {})
        model = get_model(method, **model_cfg)

        if checkpoint and os.path.exists(checkpoint):
            print(f"Loading checkpoint: {checkpoint}")
            ckpt = torch.load(checkpoint, map_location='cpu')
            if 'model_state_dict' in ckpt:
                model.load_state_dict(ckpt['model_state_dict'])
            else:
                model.load_state_dict(ckpt)

        model.eval()
        metrics = evaluate_method(model, dataset, device, method)
        all_results[method] = metrics

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*80}")
    print("EVALUATION RESULTS")
    print(f"{'='*80}")

    headers = ["Method"] + list(all_results[args.methods[0]].keys())
    rows = []
    for method in args.methods:
        row = [method] + [f"{v:.4f}" for v in all_results[method].values()]
        rows.append(row)

    print(tabulate(rows, headers=headers, tablefmt="grid"))

    results_path = os.path.join(args.output_dir, "metrics.txt")
    with open(results_path, 'w') as f:
        f.write(tabulate(rows, headers=headers, tablefmt="grid"))
    print(f"\nResults saved to {results_path}")

    if len(args.methods) >= 2:
        plot_metrics_comparison(all_results,
                               save_path=os.path.join(args.output_dir, "metrics_comparison.png"))
        print(f"Comparison chart saved to {args.output_dir}/metrics_comparison.png")


if __name__ == "__main__":
    main()
