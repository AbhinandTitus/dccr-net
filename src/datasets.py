"""
Dataset classes for DCCR-Net project.
Handles GTSRB, GTSRB-C, CURE-TSR, BTSD, corrupted training sets.
"""
import os
import json
import random
import csv
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms
from torchvision.datasets import GTSRB, ImageFolder
from PIL import Image
from typing import Optional, List, Tuple, Dict


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

CORRUPTION_TYPES = [
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
    'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
    'brightness', 'contrast', 'elastic_transform', 'pixelate',
    'jpeg_compression'
]


def get_train_transform(img_size: int = 64) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomCrop(img_size, padding=8),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_test_transform(img_size: int = 64) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_preprocess(img_size: int = 64) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# GTSRB wrapper with augmentation
# ---------------------------------------------------------------------------
class GTSRBClean(Dataset):
    """GTSRB train or test split with standard transforms."""
    def __init__(self, root: str, split: str = 'train',
                 transform: Optional[transforms.Compose] = None):
        self.ds = GTSRB(root=root, split=split, download=False)
        self.transform = transform or (get_train_transform() if split == 'train'
                                       else get_test_transform())

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        if not isinstance(img, Image.Image):
            img = transforms.ToPILImage()(img)
        return self.transform(img), label


# ---------------------------------------------------------------------------
# Corrupted training dataset (for DCM training labels)
# ---------------------------------------------------------------------------
class CorruptedTrainDataset(Dataset):
    """
    Reads from data/gtsrb_train_corrupted/labels.csv.
    Returns (image, recognition_label, corruption_type_idx, severity_normalized).
    """
    def __init__(self, csv_path: str,
                 transform: Optional[transforms.Compose] = None):
        self.transform = transform or get_train_transform()
        self.records = []
        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.records.append({
                    'filepath': row['filepath'],
                    'label': int(row['recognition_label']),
                    'corr_type': int(row['corruption_type_idx']),
                    'sev': float(row['severity_normalized']),
                })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec['filepath']).convert('RGB')
        return (self.transform(img),
                rec['label'],
                rec['corr_type'],
                rec['sev'])


# ---------------------------------------------------------------------------
# PairDataset: for DCL (paired severity k and k+1)
# ---------------------------------------------------------------------------
class PairDataset(Dataset):
    """
    For each item in the base corrupted training set, generates on-the-fly
    a version at severity k and k+1. Used for DCL loss.
    Returns (img_k, img_k1, label, corr_type, sev_k_norm, sev_k1_norm).
    """
    def __init__(self, gtsrb_root: str, split_json: str,
                 transform: Optional[transforms.Compose] = None):
        import json
        self.transform = transform or get_train_transform()
        self.gtsrb = GTSRB(root=gtsrb_root, split='train', download=False)
        with open(split_json) as f:
            split = json.load(f)
        self.train_indices = split['train_indices']
        # Pre-select corruption type and severity k for each sample
        self._pairs = []
        for i in self.train_indices:
            corr_type = random.randint(0, 14)
            sev_k = random.randint(1, 4)
            self._pairs.append((i, corr_type, sev_k))

    def __len__(self):
        return len(self._pairs)

    def __getitem__(self, idx):
        from imagecorruptions import corrupt
        img_idx, corr_type, sev_k = self._pairs[idx]
        img_pil, label = self.gtsrb[img_idx]
        if not isinstance(img_pil, Image.Image):
            img_pil = transforms.ToPILImage()(img_pil)
        img_np = np.array(img_pil.resize((64, 64)))

        try:
            img_k_np = corrupt(img_np, corruption_number=corr_type, severity=sev_k)
            img_k1_np = corrupt(img_np, corruption_number=corr_type,
                                severity=min(sev_k + 1, 5))
        except Exception:
            img_k_np = img_np
            img_k1_np = img_np

        img_k = Image.fromarray(img_k_np.clip(0, 255).astype(np.uint8))
        img_k1 = Image.fromarray(img_k1_np.clip(0, 255).astype(np.uint8))

        return (self.transform(img_k),
                self.transform(img_k1),
                label,
                corr_type,
                sev_k / 5.0,
                min(sev_k + 1, 5) / 5.0)


# ---------------------------------------------------------------------------
# GTSRB-C evaluation dataset
# ---------------------------------------------------------------------------
class GTSRBCDataset(Dataset):
    """
    GTSRB-C test set: pre-generated corrupted images.
    Filters by corruption type and severity.
    """
    def __init__(self, gtsrb_c_root: str, corruption_type: str,
                 severity: int,
                 transform: Optional[transforms.Compose] = None):
        self.transform = transform or get_test_transform()
        self.root = os.path.join(gtsrb_c_root, corruption_type,
                                  f'severity_{severity}')
        self.index_path = os.path.join(gtsrb_c_root, 'index.json')
        self.corruption_type = corruption_type
        self.severity = severity
        self.records = []
        if os.path.exists(self.index_path):
            with open(self.index_path) as f:
                index = json.load(f)
            for rec in index:
                if (rec['corruption_type'] == corruption_type
                        and rec['severity'] == severity):
                    self.records.append(rec)
        else:
            # Fallback: scan directory
            if os.path.isdir(self.root):
                for fname in sorted(os.listdir(self.root)):
                    if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.records.append({
                            'path': os.path.join(self.root, fname),
                            'label': -1,
                        })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        path = rec.get('path', os.path.join(self.root, rec.get('filename', '')))
        label = rec.get('label', -1)
        img = Image.open(path).convert('RGB')
        return self.transform(img), label


# ---------------------------------------------------------------------------
# CURE-TSR dataset (real or synthetic)
# ---------------------------------------------------------------------------
class CURETSRDataset(Dataset):
    """
    CURE-TSR recognition dataset.
    Expects folder structure: data/cure_tsr/<condition>/<class_id>/<img>
    or data/cure_tsr_synthetic/ with same structure.
    """
    def __init__(self, root: str,
                 transform: Optional[transforms.Compose] = None):
        self.transform = transform or get_test_transform()
        self.records = []
        self.is_synthetic = os.path.exists(
            os.path.join(os.path.dirname(root), 'cure_tsr', 'IS_SYNTHETIC.txt'))
        if not os.path.isdir(root):
            return
        for condition in sorted(os.listdir(root)):
            cond_dir = os.path.join(root, condition)
            if not os.path.isdir(cond_dir):
                continue
            for cls_id in sorted(os.listdir(cond_dir)):
                cls_dir = os.path.join(cond_dir, cls_id)
                if not os.path.isdir(cls_dir):
                    continue
                try:
                    label = int(cls_id)
                except ValueError:
                    continue
                for fname in sorted(os.listdir(cls_dir)):
                    if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.ppm')):
                        self.records.append({
                            'path': os.path.join(cls_dir, fname),
                            'label': label,
                            'condition': condition,
                        })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec['path']).convert('RGB')
        return self.transform(img), rec['label']


# ---------------------------------------------------------------------------
# BTSD cross-dataset
# ---------------------------------------------------------------------------
class BTSDDataset(Dataset):
    """
    Belgian Traffic Sign Dataset filtered to common GTSRB classes.
    Uses class_mapping.json: {btsd_class: gtsrb_class}
    """
    def __init__(self, root: str, mapping_path: str, split: str = 'test',
                 transform: Optional[transforms.Compose] = None):
        self.transform = transform or get_test_transform()
        self.records = []
        if not os.path.exists(mapping_path):
            return
        with open(mapping_path) as f:
            mapping = json.load(f)  # {str(btsd_class): gtsrb_class}
        split_root = os.path.join(root, split)
        if not os.path.isdir(split_root):
            return
        for btsd_cls_str in sorted(os.listdir(split_root)):
            cls_dir = os.path.join(split_root, btsd_cls_str)
            if not os.path.isdir(cls_dir):
                continue
            if btsd_cls_str not in mapping:
                continue
            gtsrb_label = mapping[btsd_cls_str]
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.ppm')):
                    self.records.append({
                        'path': os.path.join(cls_dir, fname),
                        'label': gtsrb_label,
                    })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec['path']).convert('RGB')
        return self.transform(img), rec['label']


# ---------------------------------------------------------------------------
# Track-based train/val split utility
# ---------------------------------------------------------------------------
def make_track_split(gtsrb_train: GTSRB, train_frac: float = 0.8,
                     seed: int = 42) -> Tuple[List[int], List[int]]:
    """
    Split GTSRB training by track ID (directory) to prevent data leakage.
    Returns (train_indices, val_indices).
    """
    # GTSRB stores images grouped by class/track
    # We use the last component of the path groups
    from collections import defaultdict
    track_to_indices = defaultdict(list)
    for i, (path, label) in enumerate(gtsrb_train._samples):
        track_id = os.path.dirname(path)
        track_to_indices[track_id].append(i)

    rng = random.Random(seed)
    tracks = sorted(track_to_indices.keys())
    rng.shuffle(tracks)
    split = int(len(tracks) * train_frac)
    train_tracks = set(tracks[:split])
    val_tracks = set(tracks[split:])

    train_idx = [i for t in train_tracks for i in track_to_indices[t]]
    val_idx   = [i for t in val_tracks   for i in track_to_indices[t]]
    return sorted(train_idx), sorted(val_idx)
