"""
dataset.py — Data Loading and Preprocessing for MVTec AD Zipper
Preprocessing: Bicubic Interpolation Resize, Min-Max Normalization, Limited Augmentation
"""

import os
import zipfile
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# ── Constants ──────────────────────────────────────────────────────────────────
IMG_SIZE = 224
DEFECT_CLASSES = [
    "broken_teeth", "combined", "fabric_border",
    "fabric_interior", "rough", "split_teeth", "squeezed_teeth"
]
CLASS_TO_IDX = {cls: i for i, cls in enumerate(DEFECT_CLASSES)}

# ── Extraction ─────────────────────────────────────────────────────────────────
def extract_zipper_data(zip_path: str, extract_dir: str):
    """Extract only the zipper/ folder from archive.zip."""
    if os.path.exists(os.path.join(extract_dir, "zipper", "train")):
        print("[INFO] Zipper data already extracted. Skipping.")
        return
    print("[INFO] Extracting zipper data from archive.zip ...")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zipper_members = [m for m in zf.namelist() if m.startswith("zipper/")]
        for member in zipper_members:
            zf.extract(member, extract_dir)
    print(f"[INFO] Extracted {len(zipper_members)} files to {extract_dir}")


# ── Transforms ────────────────────────────────────────────────────────────────
def get_train_transform():
    """Bicubic resize + augmentation + Min-Max normalization (no ImageNet stats)."""
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),   # → [0,1] (Min-Max normalization via ToTensor)
    ])

def get_test_transform():
    """Bicubic resize + Min-Max normalization only."""
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
    ])

def get_resnet_transform():
    """Standard ImageNet transform for ResNet-50 feature extraction."""
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ── Dataset Classes ────────────────────────────────────────────────────────────
class ZipperTrainDataset(Dataset):
    """Only normal (good) training images."""
    def __init__(self, data_root: str, transform=None):
        self.img_paths = []
        train_good = os.path.join(data_root, "zipper", "train", "good")
        for fname in sorted(os.listdir(train_good)):
            if fname.lower().endswith(".png"):
                self.img_paths.append(os.path.join(train_good, fname))
        self.transform = transform or get_train_transform()
        print(f"[Dataset] Train — {len(self.img_paths)} normal images")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.transform(img), 0, self.img_paths[idx]


class ZipperTestDataset(Dataset):
    """Test images (good + all defect types)."""
    def __init__(self, data_root: str, transform=None):
        self.img_paths = []
        self.labels = []   # 0 = good, 1..7 = defect class index+1
        self.mask_paths = []
        self.defect_names = []

        test_dir = os.path.join(data_root, "zipper", "test")
        gt_dir   = os.path.join(data_root, "zipper", "ground_truth")

        for split in sorted(os.listdir(test_dir)):
            split_path = os.path.join(test_dir, split)
            if not os.path.isdir(split_path):
                continue
            for fname in sorted(os.listdir(split_path)):
                if not fname.lower().endswith(".png"):
                    continue
                self.img_paths.append(os.path.join(split_path, fname))
                if split == "good":
                    self.labels.append(0)
                    self.mask_paths.append(None)
                    self.defect_names.append("good")
                else:
                    self.labels.append(1)  # binary: anomaly
                    mask_name = fname.replace(".png", "_mask.png")
                    mask_path = os.path.join(gt_dir, split, mask_name)
                    self.mask_paths.append(mask_path if os.path.exists(mask_path) else None)
                    self.defect_names.append(split)

        self.transform = transform or get_test_transform()
        n_good = self.labels.count(0)
        n_defect = self.labels.count(1)
        print(f"[Dataset] Test  — {n_good} good, {n_defect} defective = {len(self.img_paths)} total")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        x   = self.transform(img)
        return x, self.labels[idx], self.img_paths[idx]

    def get_defect_name(self, idx):
        return self.defect_names[idx]

    def get_mask(self, idx):
        mp = self.mask_paths[idx]
        if mp is None:
            return None
        return Image.open(mp).convert("L")


class ZipperResNetDataset(Dataset):
    """All zipper images (train + test) for ResNet-50 feature extraction."""
    def __init__(self, data_root: str):
        self.img_paths = []
        self.labels = []
        self.defect_names = []

        # train good
        train_good = os.path.join(data_root, "zipper", "train", "good")
        for fname in sorted(os.listdir(train_good)):
            if fname.lower().endswith(".png"):
                self.img_paths.append(os.path.join(train_good, fname))
                self.labels.append(0)
                self.defect_names.append("good_train")

        # test
        test_dir = os.path.join(data_root, "zipper", "test")
        for split in sorted(os.listdir(test_dir)):
            split_path = os.path.join(test_dir, split)
            if not os.path.isdir(split_path):
                continue
            for fname in sorted(os.listdir(split_path)):
                if not fname.lower().endswith(".png"):
                    continue
                self.img_paths.append(os.path.join(split_path, fname))
                self.labels.append(0 if split == "good" else 1)
                self.defect_names.append(split)

        self.transform = get_resnet_transform()
        print(f"[ResNetDataset] {len(self.img_paths)} total images")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx], self.defect_names[idx]


def get_dataloaders(data_root: str, batch_size: int = 16):
    train_ds = ZipperTrainDataset(data_root, get_train_transform())
    test_ds  = ZipperTestDataset(data_root, get_test_transform())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, test_loader, train_ds, test_ds
