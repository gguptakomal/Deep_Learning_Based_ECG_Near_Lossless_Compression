"""
models/unet.py
==============
Small U-Net for trace mask prediction on ECG images.

Used in the layer separation stage for real (scanned) ECG images
where ground-truth masks are not available. Trained on synthetic
images and fine-tuned on annotated real images.

Architecture: 4-level encoder-decoder with skip connections.
Input : RGB image (3 channels)
Output: binary mask  (1 channel, sigmoid)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive conv-BN-ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    """
    A lightweight U-Net with 4 encoder/decoder levels.

    Parameters
    ----------
    in_channels : int
        Number of input channels (3 for RGB).
    out_channels : int
        Number of output channels (1 for binary mask).
    base_features : int
        Number of feature maps at the first level (doubles each level).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_features: int = 32,
    ):
        super().__init__()
        f = base_features

        # Encoder path
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = DoubleConv(f, f * 2)
        self.enc3 = DoubleConv(f * 2, f * 4)
        self.enc4 = DoubleConv(f * 4, f * 8)

        # Bottleneck
        self.bottleneck = DoubleConv(f * 8, f * 16)

        # Decoder path (transposed conv for upsampling)
        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, 2, stride=2)
        self.dec4 = DoubleConv(f * 16, f * 8)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, 2, stride=2)
        self.dec3 = DoubleConv(f * 8, f * 4)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, 2, stride=2)
        self.dec2 = DoubleConv(f * 4, f * 2)

        self.up1 = nn.ConvTranspose2d(f * 2, f, 2, stride=2)
        self.dec1 = DoubleConv(f * 2, f)

        # Final 1×1 conv
        self.final = nn.Conv2d(f, out_channels, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        # Pad input to be divisible by 16
        _, _, h, w = x.shape
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder with skip connections
        d4 = self.up4(b)
        d4 = self._crop_and_cat(d4, e4)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = self._crop_and_cat(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = self._crop_and_cat(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self._crop_and_cat(d1, e1)
        d1 = self.dec1(d1)

        out = self.final(d1)

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]

        return torch.sigmoid(out)

    @staticmethod
    def _crop_and_cat(upsampled, skip):
        """Centre-crop skip to match upsampled spatial dims, then concat."""
        _, _, h_up, w_up = upsampled.shape
        _, _, h_sk, w_sk = skip.shape
        dh = (h_sk - h_up) // 2
        dw = (w_sk - w_up) // 2
        skip_cropped = skip[:, :, dh:dh + h_up, dw:dw + w_up]
        return torch.cat([upsampled, skip_cropped], dim=1)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = SmallUNet(in_channels=3, out_channels=1, base_features=32)
    print(f"SmallUNet parameters: {count_parameters(model):,}")

    # Test forward pass
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {y.shape}")
    print(f"Output range: [{y.min().item():.4f}, {y.max().item():.4f}]")
