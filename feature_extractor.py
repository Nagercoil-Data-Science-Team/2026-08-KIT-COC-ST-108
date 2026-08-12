"""
feature_extractor.py — Deep Feature Extraction using ResNet-50
Extracts surface, texture, and structural features from multiple intermediate layers.
"""

import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from torch.utils.data import DataLoader


class ResNet50FeatureExtractor(nn.Module):
    """
    Multi-scale feature extractor from ResNet-50.
    Hooks into layer1 (surface), layer2 (texture), layer3 (structural).
    """
    def __init__(self, device='cpu'):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        backbone.eval()

        # Split into stages
        self.stage0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1   # surface features   — 256 ch, 56×56
        self.layer2 = backbone.layer2   # texture features   — 512 ch, 28×28
        self.layer3 = backbone.layer3   # structural features— 1024 ch,14×14
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.device = device

        for p in self.parameters():
            p.requires_grad = False

        self.to(device)

    @torch.no_grad()
    def forward(self, x):
        x = x.to(self.device)
        x = self.stage0(x)
        f1 = self.layer1(x)             # surface
        f2 = self.layer2(f1)            # texture
        f3 = self.layer3(f2)            # structural

        # Global average pool each feature map
        p1 = self.pool(f1).flatten(1)   # (B, 256)
        p2 = self.pool(f2).flatten(1)   # (B, 512)
        p3 = self.pool(f3).flatten(1)   # (B, 1024)

        # Concatenate: 256 + 512 + 1024 = 1792-dim feature
        feat = torch.cat([p1, p2, p3], dim=1)
        return feat, {"surface": p1, "texture": p2, "structural": p3}


def extract_all_features(dataset, device='cpu', batch_size=16):
    """
    Extract ResNet-50 features for all images in a dataset.
    Returns:
        features  : np.ndarray (N, 1792)
        labels    : np.ndarray (N,)
        defect_names: list[str]
    """
    extractor = ResNet50FeatureExtractor(device=device)
    extractor.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_features = []
    all_labels   = []
    all_names    = []

    print("[INFO] Extracting ResNet-50 features ...")
    for i, batch in enumerate(loader):
        imgs, labels, names = batch
        imgs = imgs.to(device)
        with torch.no_grad():
            feat, _ = extractor(imgs)
        all_features.append(feat.cpu().numpy())
        all_labels.extend(labels.tolist())
        all_names.extend(names if isinstance(names, list) else list(names))
        if (i + 1) % 5 == 0:
            print(f"  Batch {i+1}/{len(loader)}")

    features = np.vstack(all_features)
    labels   = np.array(all_labels)
    print(f"[INFO] Features extracted: {features.shape}")
    return features, labels, all_names
