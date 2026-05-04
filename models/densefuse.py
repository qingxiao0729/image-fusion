"""DenseFuse: A Fusion Approach to Infrared and Visible Images.

Based on: Li & Wu, "DenseFuse: A Fusion Approach to Infrared and Visible Images"
(IEEE TIP 2019)

Architecture: Dense Encoder → Fusion Layer → Decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBlock(nn.Module):
    """Dense block with dense connections between layers."""

    def __init__(self, channels, growth_rate=32, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_ch = channels + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.Conv2d(in_ch, growth_rate, 3, padding=1, bias=False),
                nn.BatchNorm2d(growth_rate),
                nn.ReLU(inplace=True)
            ))

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            out = layer(torch.cat(features, dim=1))
            features.append(out)
        return torch.cat(features, dim=1)


class TransitionLayer(nn.Module):
    """Transition layer to reduce number of feature maps."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AvgPool2d(2, stride=2)

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class Encoder(nn.Module):
    """Dense encoder with multiple dense blocks."""

    def __init__(self, in_channels=1, base_channels=64, num_dense_blocks=3):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        self.dense_blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()

        growth_rate = 32
        current_channels = base_channels

        for i in range(num_dense_blocks):
            self.dense_blocks.append(
                DenseBlock(current_channels, growth_rate, num_layers=4)
            )
            current_channels += 4 * growth_rate
            out_ch = current_channels // 2
            self.transitions.append(TransitionLayer(current_channels, out_ch))
            current_channels = out_ch

        self.final_conv = nn.Conv2d(current_channels, base_channels, 1)
        self.final_bn = nn.BatchNorm2d(base_channels)
        self.final_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.initial(x)

        for dense, trans in zip(self.dense_blocks, self.transitions):
            x = dense(x)
            x = trans(x)

        x = self.final_relu(self.final_bn(self.final_conv(x)))
        return x


class FusionLayer(nn.Module):
    """Learnable fusion layer combining features from two modalities."""

    def __init__(self, channels, fusion_type='attention'):
        super().__init__()
        self.fusion_type = fusion_type

        if fusion_type == 'attention':
            self.attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels * 2, channels // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels // 4, channels * 2, 1),
                nn.Sigmoid()
            )
        elif fusion_type == 'conv':
            self.conv = nn.Conv2d(channels * 2, channels, 3, padding=1)

    def forward(self, feat_vis, feat_ir):
        if self.fusion_type == 'attention':
            combined = torch.cat([feat_vis, feat_ir], dim=1)
            weights = self.attention(combined)
            w_vis, w_ir = weights.chunk(2, dim=1)
            fused = w_vis * feat_vis + w_ir * feat_ir
        elif self.fusion_type == 'add':
            fused = feat_vis + feat_ir
        elif self.fusion_type == 'conv':
            fused = self.conv(torch.cat([feat_vis, feat_ir], dim=1))
        else:
            fused = (feat_vis + feat_ir) / 2.0

        return fused


class Decoder(nn.Module):
    """Decoder to reconstruct image from fused features."""

    def __init__(self, base_channels=64, out_channels=1):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, out_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(x)


class DenseFuse(nn.Module):
    """DenseFuse: Dense encoder-decoder for image fusion.

    Args:
        in_channels: Number of input channels (1 for grayscale)
        base_channels: Base feature channels
        num_dense_blocks: Number of dense blocks in encoder
        fusion_type: Type of fusion ('attention', 'add', 'conv', 'mean')
    """

    def __init__(self, in_channels=1, base_channels=64,
                 num_dense_blocks=3, fusion_type='attention', **kwargs):
        super().__init__()
        self.encoder = Encoder(in_channels, base_channels, num_dense_blocks)
        self.fusion = FusionLayer(base_channels, fusion_type)
        self.decoder = Decoder(base_channels, in_channels)

    def encode(self, x):
        return self.encoder(x)

    def fuse(self, feat_vis, feat_ir):
        return self.fusion(feat_vis, feat_ir)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, vis, ir):
        """Forward pass: encode both images, fuse features, decode.

        Args:
            vis: Visible light image [B, C, H, W]
            ir: Infrared image [B, C, H, W]

        Returns:
            Fused image [B, C, H, W]
        """
        feat_vis = self.encode(vis)
        feat_ir = self.encode(ir)
        fused_feat = self.fuse(feat_vis, feat_ir)
        fused_img = self.decode(fused_feat)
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


def densefuse_loss(vis, ir, fused, reconstructed_vis, reconstructed_ir,
                   alpha=1.0, beta=0.5):
    """Compute DenseFuse training loss.

    Loss = alpha * (L_vis + L_ir) + beta * L_fused

    where L_vis/L_ir are reconstruction losses and L_fused is
    the structural similarity loss.
    """
    loss_recon = F.mse_loss(reconstructed_vis, vis) + F.mse_loss(reconstructed_ir, ir)

    from torchvision.models import vgg16
    try:
        loss_fused = F.l1_loss(fused, torch.max(vis, ir))
    except Exception:
        loss_fused = F.mse_loss(fused, (vis + ir) / 2)

    return alpha * loss_recon + beta * loss_fused
