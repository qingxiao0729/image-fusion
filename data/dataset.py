"""PyTorch Dataset for multimodal image fusion.

Supports paired visible-infrared image loading with data augmentation.
"""

import os
import random
import numpy as np
import cv2
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class FusionDataset(Dataset):
    """Dataset for paired visible-infrared image fusion.

    Args:
        data_dir: Root directory containing 'vis/' and 'ir/' subdirectories
        image_size: Target image size (images will be resized to this)
        split: 'train' or 'val'
        train_ratio: Fraction of data used for training
        augment: Whether to apply data augmentation (training only)
    """

    def __init__(self, data_dir, image_size=256, split='train',
                 train_ratio=0.8, augment=True, seed=42):
        self.data_dir = data_dir
        self.image_size = image_size
        self.split = split
        self.augment = augment and (split == 'train')

        vis_dir = os.path.join(data_dir, 'vis')
        ir_dir = os.path.join(data_dir, 'ir')

        vis_files = sorted([
            f for f in os.listdir(vis_dir)
            if f.endswith(('.png', '.jpg', '.bmp', '.tif'))
        ])
        ir_files = sorted([
            f for f in os.listdir(ir_dir)
            if f.endswith(('.png', '.jpg', '.bmp', '.tif'))
        ])

        common_names = set(vis_files) & set(ir_files)
        all_pairs = sorted(list(common_names))

        random.seed(seed)
        random.shuffle(all_pairs)

        split_idx = int(len(all_pairs) * train_ratio)
        if split == 'train':
            self.pairs = all_pairs[:split_idx]
        else:
            self.pairs = all_pairs[split_idx:]

        self.vis_dir = vis_dir
        self.ir_dir = ir_dir

    def __len__(self):
        return len(self.pairs)

    def _load_image(self, path, grayscale=True):
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to load image: {path}")
        if grayscale:
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _resize(self, img):
        return cv2.resize(img, (self.image_size, self.image_size),
                          interpolation=cv2.INTER_LINEAR)

    def _augment(self, vis, ir):
        if random.random() > 0.5:
            vis = np.fliplr(vis).copy()
            ir = np.fliplr(ir).copy()

        if random.random() > 0.5:
            vis = np.flipud(vis).copy()
            ir = np.flipud(ir).copy()

        if random.random() > 0.5:
            k = random.choice([1, 2, 3])
            vis = np.rot90(vis, k).copy()
            ir = np.rot90(ir, k).copy()

        return vis, ir

    def _to_tensor(self, img):
        img = img.astype(np.float32) / 255.0
        if len(img.shape) == 2:
            img = img[np.newaxis, :, :]
        else:
            img = img.transpose(2, 0, 1)
        return torch.from_numpy(img)

    def __getitem__(self, idx):
        name = self.pairs[idx]

        vis_path = os.path.join(self.vis_dir, name)
        ir_path = os.path.join(self.ir_dir, name)

        vis = self._load_image(vis_path, grayscale=True)
        ir = self._load_image(ir_path, grayscale=True)

        vis = self._resize(vis)
        ir = self._resize(ir)

        if self.augment:
            vis, ir = self._augment(vis, ir)

        vis_tensor = self._to_tensor(vis)
        ir_tensor = self._to_tensor(ir)

        return {
            'vis': vis_tensor,
            'ir': ir_tensor,
            'name': os.path.splitext(name)[0]
        }


def get_dataloader(data_dir, image_size=256, batch_size=8,
                   split='train', num_workers=4, augment=True):
    """Create a DataLoader for the fusion dataset."""
    dataset = FusionDataset(
        data_dir=data_dir,
        image_size=image_size,
        split=split,
        augment=augment
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')
    )

    return loader
