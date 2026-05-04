"""Download and prepare TNO dataset for image fusion.

TNO dataset contains multispectral nighttime images including:
- Visual (visible light) images
- Near-infrared (NIR) images
- Long-wave infrared (LWIR) images

Usage:
    python data/download_tno.py [--output_dir data/tno]
"""

import argparse
import os
import sys
import zipfile
import urllib.request
from pathlib import Path
from tqdm import tqdm


TNO_URL = "https://figshare.com/ndownloader/articles/20078613/versions/1"
TNO_ZIP = "20078613.zip"


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def prepare_tno_dataset(output_dir):
    """Prepare paired visible-infrared image pairs from TNO dataset."""
    vis_dir = os.path.join(output_dir, "vis")
    ir_dir = os.path.join(output_dir, "ir")
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(ir_dir, exist_ok=True)

    import cv2
    import numpy as np
    from pathlib import Path

    raw_dir = os.path.join(output_dir, "raw")
    image_extensions = {'.png', '.bmp', '.tif', '.tiff', '.jpg', '.jpeg'}

    all_images = sorted([
        f for f in Path(raw_dir).rglob("*")
        if f.suffix.lower() in image_extensions
    ])

    if len(all_images) == 0:
        print("No images found in raw directory. Please check the dataset structure.")
        return

    print(f"Found {len(all_images)} images. Organizing into vis/ir pairs...")

    vis_images = []
    ir_images = []

    for img_path in all_images:
        name = img_path.stem.lower()
        parent = img_path.parent.name.lower()

        if 'vis' in parent or 'visible' in parent or 'rgb' in parent:
            vis_images.append(img_path)
        elif 'ir' in parent or 'infrared' in parent or 'nir' in parent or 'lwir' in parent:
            ir_images.append(img_path)
        elif 'reg' in name or 'transformed' in name:
            continue
        else:
            parts = name.replace('-', '_').split('_')
            for part in parts:
                if 'vis' in part:
                    vis_images.append(img_path)
                    break
                elif 'ir' in part:
                    ir_images.append(img_path)
                    break

    if len(vis_images) == 0 and len(ir_images) == 0:
        print("Could not auto-detect vis/ir pairs. Using first half as vis, second half as ir.")
        mid = len(all_images) // 2
        vis_images = all_images[:mid]
        ir_images = all_images[mid:]

    paired_count = min(len(vis_images), len(ir_images))
    print(f"Found {paired_count} image pairs.")

    for i in range(paired_count):
        vis_img = cv2.imread(str(vis_images[i]))
        ir_img = cv2.imread(str(ir_images[i]), cv2.IMREAD_GRAYSCALE)

        if vis_img is None or ir_img is None:
            print(f"Warning: Could not read pair {i}, skipping.")
            continue

        if len(vis_img.shape) == 3:
            vis_gray = cv2.cvtColor(vis_img, cv2.COLOR_BGR2GRAY)
        else:
            vis_gray = vis_img

        h, w = vis_gray.shape[:2]
        ir_resized = cv2.resize(ir_img, (w, h))

        cv2.imwrite(os.path.join(vis_dir, f"{i:04d}.png"), vis_gray)
        cv2.imwrite(os.path.join(ir_dir, f"{i:04d}.png"), ir_resized)

    print(f"Saved {paired_count} pairs to {vis_dir} and {ir_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download TNO dataset")
    parser.add_argument("--output_dir", type=str, default="data/tno",
                        help="Output directory for dataset")
    parser.add_argument("--skip_download", action="store_true",
                        help="Skip download, only organize existing files")
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    zip_path = os.path.join(output_dir, TNO_ZIP)

    if not args.skip_download:
        if os.path.exists(zip_path):
            print(f"Zip file already exists: {zip_path}")
        else:
            print(f"Downloading TNO dataset...")
            try:
                download_url(TNO_URL, zip_path)
            except Exception as e:
                print(f"Download failed: {e}")
                print("\nPlease download the TNO dataset manually:")
                print("1. Visit: https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/20078613")
                print("2. Download and extract to:", output_dir)
                print("3. Run this script with --skip_download")
                return

        raw_dir = os.path.join(output_dir, "raw")
        if not os.path.exists(raw_dir):
            print("Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(raw_dir)
            print("Extraction complete.")

    print("Organizing dataset into paired vis/ir images...")
    prepare_tno_dataset(output_dir)
    print("Done!")


if __name__ == "__main__":
    main()
