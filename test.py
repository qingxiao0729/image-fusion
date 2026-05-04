"""Inference script for image fusion.

Usage:
    python test.py --method wavelet --data_dir data/tno
    python test.py --method densefuse --checkpoint checkpoints/densefuse_best.pth --data_dir data/tno
"""

import argparse
import os
import torch
import numpy as np
import cv2
from tqdm import tqdm
from pathlib import Path

from data.dataset import FusionDataset
from models import get_model


def load_model(method, checkpoint=None, **kwargs):
    """Load fusion model."""
    model = get_model(method, **kwargs)

    if checkpoint and os.path.exists(checkpoint):
        print(f"Loading checkpoint: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location='cpu')
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        model.eval()
    elif method in ['densefuse', 'swin_fusion']:
        print(f"Warning: No checkpoint provided for {method}. Using random weights.")

    return model


def fuse_single(model, vis, ir, device, method):
    """Fuse a single pair of images."""
    if method == 'wavelet':
        vis_np = vis.squeeze().cpu().numpy()
        ir_np = ir.squeeze().cpu().numpy()
        fused = model.fuse(vis_np, ir_np)
        return torch.from_numpy(fused).unsqueeze(0)
    else:
        model = model.to(device)
        vis = vis.unsqueeze(0).to(device)
        ir = ir.unsqueeze(0).to(device)

        with torch.no_grad():
            fused = model(vis, ir)

        return fused.squeeze(0).cpu()


def main():
    parser = argparse.ArgumentParser(description="Image fusion inference")
    parser.add_argument("--method", type=str, default="wavelet",
                        choices=["wavelet", "densefuse", "swin_fusion"],
                        help="Fusion method")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Model checkpoint path")
    parser.add_argument("--data_dir", type=str, default="data/tno",
                        help="Dataset directory")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Output directory for fused images")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Image size")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Config file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Method: {args.method}")

    import yaml
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    model_cfg = config['model'].get(args.method, {})
    model = load_model(args.method, args.checkpoint, **model_cfg)
    model.eval()

    dataset = FusionDataset(args.data_dir, args.image_size, split='val', augment=False)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Processing {len(dataset)} image pairs...")

    for i in tqdm(range(len(dataset))):
        sample = dataset[i]
        vis = sample['vis']
        ir = sample['ir']
        name = sample['name']

        fused = fuse_single(model, vis, ir, device, args.method)

        fused_np = fused.squeeze().numpy()
        fused_np = (fused_np * 255).clip(0, 255).astype(np.uint8)

        save_path = os.path.join(args.output_dir, f"{name}_fused.png")
        cv2.imwrite(save_path, fused_np)

    print(f"Fused images saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
