"""
model.py — ECA Attention-Based Denoising Autoencoder (ECA-DAE)
Unsupervised anomaly detection via reconstruction error on normal images.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── ECA (Efficient Channel Attention) Module ──────────────────────────────────
class ECABlock(nn.Module):
    """
    Efficient Channel Attention (Wang et al., 2020).
    Adaptive 1D conv kernel size based on channel count.
    """
    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs(math.log2(channels) / gamma + b / gamma))
        k = t if t % 2 else t + 1           # nearest odd
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv     = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)                 # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        y = self.conv(y)                     # (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)# (B, C, 1, 1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


# ── Encoder Block ─────────────────────────────────────────────────────────────
class EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.eca  = ECABlock(out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.conv(x)
        x = self.eca(x)
        return self.pool(x), x              # pooled, skip-connection


# ── Decoder Block ─────────────────────────────────────────────────────────────
class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.eca  = ECABlock(out_ch)

    def forward(self, x):
        x = self.up(x)
        x = self.conv(x)
        x = self.eca(x)
        return x


# ── Bottleneck ────────────────────────────────────────────────────────────────
class Bottleneck(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.3),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.eca = ECABlock(ch)

    def forward(self, x):
        return self.eca(self.block(x))


# ── ECA-DAE ───────────────────────────────────────────────────────────────────
class ECADAE(nn.Module):
    """
    ECA Attention-Based Denoising Autoencoder.
    Input:  (B, 3, 224, 224)
    Output: (B, 3, 224, 224)  reconstruction
    """
    def __init__(self, noise_factor: float = 0.1):
        super().__init__()
        self.noise_factor = noise_factor

        # Encoder  (224 → 112 → 56 → 28 → 14)
        self.enc1 = EncoderBlock(3,   32)
        self.enc2 = EncoderBlock(32,  64)
        self.enc3 = EncoderBlock(64,  128)
        self.enc4 = EncoderBlock(128, 256)

        # Bottleneck  (14×14 × 256)
        self.bottleneck = Bottleneck(256)

        # Decoder  (14 → 28 → 56 → 112 → 224)
        self.dec4 = DecoderBlock(256, 128)
        self.dec3 = DecoderBlock(128, 64)
        self.dec2 = DecoderBlock(64,  32)
        self.dec1 = DecoderBlock(32,  16)

        self.out_conv = nn.Sequential(
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid()
        )

    def add_noise(self, x):
        if self.training and self.noise_factor > 0:
            noise = torch.randn_like(x) * self.noise_factor
            return torch.clamp(x + noise, 0., 1.)
        return x

    def forward(self, x):
        x_noisy = self.add_noise(x)

        # Encode
        x1, _ = self.enc1(x_noisy)
        x2, _ = self.enc2(x1)
        x3, _ = self.enc3(x2)
        x4, _ = self.enc4(x3)

        # Bottleneck
        xb = self.bottleneck(x4)

        # Decode
        xd = self.dec4(xb)
        xd = self.dec3(xd)
        xd = self.dec2(xd)
        xd = self.dec1(xd)

        return self.out_conv(xd)

    @torch.no_grad()
    def anomaly_score(self, x):
        """Per-image MSE reconstruction error (anomaly score)."""
        self.eval()
        recon = self.forward(x)
        score = F.mse_loss(recon, x, reduction='none').mean(dim=(1, 2, 3))
        return score.cpu().numpy(), recon.cpu()


# ── Combined Loss ─────────────────────────────────────────────────────────────
class CombinedLoss(nn.Module):
    """MSE + Structural Similarity proxy (SSIM via mean difference)."""
    def __init__(self, alpha: float = 0.85):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        mse  = F.mse_loss(pred, target)
        mae  = F.l1_loss(pred, target)
        loss = self.alpha * mse + (1 - self.alpha) * mae
        return loss
