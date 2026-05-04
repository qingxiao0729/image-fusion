"""Training script for deep learning fusion models.

Usage:
    python train.py --model densefuse --epochs 100 --batch_size 8
    python train.py --model swin_fusion --epochs 50 --lr 0.0005
"""

import argparse
import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
import numpy as np

from data.dataset import get_dataloader
from models import get_model


def load_config(config_path="configs/default.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def reconstruction_loss(output, target):
    """MSE + L1 combined loss."""
    return nn.functional.mse_loss(output, target) + nn.functional.l1_loss(output, target)


def total_variation_loss(img):
    """Total variation loss for smoothness."""
    tv_h = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).mean()
    tv_w = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).mean()
    return tv_h + tv_w


def train_one_epoch(model, dataloader, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        vis = batch['vis'].to(device)
        ir = batch['ir'].to(device)

        optimizer.zero_grad()

        feat_vis = model.encode(vis)
        feat_ir = model.encode(ir)
        fused_feat = model.fuse(feat_vis, feat_ir)
        fused = model.decode(fused_feat)

        rec_vis = model.decode(feat_vis)
        rec_ir = model.decode(feat_ir)

        loss_rec = reconstruction_loss(rec_vis, vis) + reconstruction_loss(rec_ir, ir)
        loss_fusion = nn.functional.l1_loss(fused, torch.max(vis, ir))
        loss_tv = total_variation_loss(fused) * 0.01

        loss = loss_rec + 0.5 * loss_fusion + loss_tv

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / num_batches


def validate(model, dataloader, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            vis = batch['vis'].to(device)
            ir = batch['ir'].to(device)

            feat_vis = model.encode(vis)
            feat_ir = model.encode(ir)
            fused = model.decode(model.fuse(feat_vis, feat_ir))

            loss = nn.functional.l1_loss(fused, torch.max(vis, ir))
            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description="Train fusion model")
    parser.add_argument("--model", type=str, default="densefuse",
                        choices=["densefuse", "swin_fusion"],
                        help="Model to train")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Config file path")
    parser.add_argument("--data_dir", type=str, default="data/tno",
                        help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Image size")
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = load_config(args.config)
    model_cfg = config['model'].get(args.model, {})

    print(f"Creating model: {args.model}")
    model = get_model(args.model, **model_cfg).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    train_loader = get_dataloader(
        args.data_dir, args.image_size, args.batch_size, 'train'
    )
    val_loader = get_dataloader(
        args.data_dir, args.image_size, args.batch_size, 'val', augment=False
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=config['train']['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    print(f"\nStarting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_loss = validate(model, val_loader, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(args.save_dir, f"{args.model}_best.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, save_path)
            print(f"  -> Saved best model to {save_path}")

    save_path = os.path.join(args.save_dir, f"{args.model}_final.pth")
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
    }, save_path)
    print(f"\nTraining complete. Final model saved to {save_path}")


if __name__ == "__main__":
    main()
