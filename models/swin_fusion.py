"""SwinFusion: Swin Transformer based image fusion.

Inspired by: Ma et al., "SwinFusion: Cross-domain Long-range Learning
for General Image Fusion" (IEEE/CAA JAS 2022)

Uses Swin Transformer blocks for cross-modal feature extraction and fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention."""

    def __init__(self, dim, window_size, num_heads, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class SwinTransformerBlock(nn.Module):
    """Swin Transformer Block with window attention and shifted window."""

    def __init__(self, dim, num_heads, window_size=8, shift_size=0,
                 mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, qkv_bias)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim)
        )

    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + x

        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """Image to Patch Embedding."""

    def __init__(self, in_channels=1, embed_dim=96, patch_size=4):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class PatchUnEmbed(nn.Module):
    """Patch Embedding to Image."""

    def __init__(self, embed_dim=96, out_channels=1, patch_size=4):
        super().__init__()
        self.proj = nn.ConvTranspose2d(embed_dim, out_channels, patch_size, patch_size)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.proj(x)
        return x


class CrossModalAttention(nn.Module):
    """Cross-modal attention for fusing features from different modalities."""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.q_vis = nn.Linear(dim, dim)
        self.k_ir = nn.Linear(dim, dim)
        self.v_ir = nn.Linear(dim, dim)

        self.q_ir = nn.Linear(dim, dim)
        self.k_vis = nn.Linear(dim, dim)
        self.v_vis = nn.Linear(dim, dim)

        self.proj_vis = nn.Linear(dim, dim)
        self.proj_ir = nn.Linear(dim, dim)

        self.norm = nn.LayerNorm(dim)

    def forward(self, feat_vis, feat_ir):
        B, N, C = feat_vis.shape
        h = self.num_heads

        q_v = self.q_vis(feat_vis).reshape(B, N, h, C // h).permute(0, 2, 1, 3)
        k_i = self.k_ir(feat_ir).reshape(B, N, h, C // h).permute(0, 2, 1, 3)
        v_i = self.v_ir(feat_ir).reshape(B, N, h, C // h).permute(0, 2, 1, 3)

        attn_vi = (q_v @ k_i.transpose(-2, -1)) * self.scale
        attn_vi = attn_vi.softmax(dim=-1)
        enhanced_vis = (attn_vi @ v_i).transpose(1, 2).reshape(B, N, C)
        enhanced_vis = self.proj_vis(enhanced_vis)

        q_i = self.q_ir(feat_ir).reshape(B, N, h, C // h).permute(0, 2, 1, 3)
        k_v = self.k_vis(feat_vis).reshape(B, N, h, C // h).permute(0, 2, 1, 3)
        v_v = self.v_vis(feat_vis).reshape(B, N, h, C // h).permute(0, 2, 1, 3)

        attn_iv = (q_i @ k_v.transpose(-2, -1)) * self.scale
        attn_iv = attn_iv.softmax(dim=-1)
        enhanced_ir = (attn_iv @ v_v).transpose(1, 2).reshape(B, N, C)
        enhanced_ir = self.proj_ir(enhanced_ir)

        fused = self.norm((feat_vis + enhanced_vis + feat_ir + enhanced_ir) / 2.0)
        return fused


class SwinFusionBlock(nn.Module):
    """A single SwinFusion block with local and cross-modal attention."""

    def __init__(self, dim, num_heads, window_size=8, depth=2):
        super().__init__()
        self.local_blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=(window_size // 2 if i % 2 == 1 else 0)
            )
            for i in range(depth)
        ])
        self.cross_attn = CrossModalAttention(dim, num_heads)

    def forward(self, feat_vis, feat_ir, H, W):
        for blk in self.local_blocks:
            feat_vis = blk(feat_vis, H, W)
            feat_ir = blk(feat_ir, H, W)

        fused = self.cross_attn(feat_vis, feat_ir)
        return fused


class SwinFusion(nn.Module):
    """Swin Transformer based image fusion network.

    Args:
        in_channels: Input channels (1 for grayscale)
        embed_dim: Patch embedding dimension
        depths: Number of blocks at each level
        num_heads: Number of attention heads at each level
        window_size: Window size for attention
    """

    def __init__(self, in_channels=1, embed_dim=96,
                 depths=None, num_heads=None, window_size=8, **kwargs):
        super().__init__()
        if depths is None:
            depths = [2, 2, 6, 2]
        if num_heads is None:
            num_heads = [3, 6, 12, 24]

        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size=1)
        self.patch_unembed = PatchUnEmbed(embed_dim, in_channels, patch_size=1)

        self.fusion_blocks = nn.ModuleList()
        for i, (d, h) in enumerate(zip(depths, num_heads)):
            self.fusion_blocks.append(
                SwinFusionBlock(
                    dim=embed_dim,
                    num_heads=min(h, 8),
                    window_size=window_size,
                    depth=d
                )
            )

        self.output = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, vis, ir):
        """Forward pass.

        Args:
            vis: Visible image [B, C, H, W]
            ir: Infrared image [B, C, H, W]

        Returns:
            Fused image [B, C, H, W]
        """
        feat_vis, H, W = self.patch_embed(vis)
        feat_ir, _, _ = self.patch_embed(ir)

        fused = None
        for block in self.fusion_blocks:
            fused = block(feat_vis, feat_ir, H, W)

        fused_img = self.patch_unembed(fused, H, W)
        fused_img = self.output(fused_img)

        return fused_img

    def __call__(self, vis, ir):
        if isinstance(vis, torch.Tensor) and vis.dim() == 3:
            vis = vis.unsqueeze(0)
            ir = ir.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False

        result = self.forward(vis, ir)

        if squeeze:
            result = result.squeeze(0)
        return result
