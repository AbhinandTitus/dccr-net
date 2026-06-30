"""
Training pipeline for DCCR-Net Fix Run (FiLM v2).
Three-stage training for DCCRResNet50: backbone → FiLM/DCM → joint finetune.
Usage: python3 src/train.py --run <name>
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import transforms
from torchvision.datasets import GTSRB

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import build_model, DCCRResNet50, DCCRResNet50_NoDCCR
from src.losses import DCCRLoss
from src.datasets import (
    CorruptedTrainDataset, get_train_transform, get_test_transform,
    get_preprocess, CORRUPTION_TYPES
)
from src.augmentations import AugMixDataset, jsd_loss, augmax_select

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE  = 64       # RTX 3060 Laptop 5GB
USE_AMP     = torch.cuda.is_available()
NUM_WORKERS = 4
PIN_MEMORY  = torch.cuda.is_available()
IMG_SIZE    = 64
GTSRB_ROOT  = 'data/gtsrb'
DATA_ROOT   = 'data'
MODELS_DIR  = 'trained_models'
LOGS_DIR    = 'logs'
CKPTS_DIR   = 'checkpoints'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(CKPTS_DIR, exist_ok=True)


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def log(msg: str, also_fix_log: bool = True):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS_DIR, 'master_progress.log'), 'a') as f:
        f.write(line + '\n')
    if also_fix_log:
        with open(os.path.join(LOGS_DIR, 'fix_run_progress.log'), 'a') as f:
            f.write(line + '\n')


def log_err(msg: str):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] ERROR: {msg}"
    print(line, file=sys.stderr, flush=True)
    with open(os.path.join(LOGS_DIR, 'errors.log'), 'a') as f:
        f.write(line + '\n')


def write_csv_row(path: str, row: list, header: Optional[list] = None):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new and header:
            w.writerow(header)
        w.writerow(row)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
class WrappedGTSRB(Dataset):
    """GTSRB subset with transform."""
    def __init__(self, base_ds, indices, transform):
        self.base = base_ds
        self.indices = indices
        self.transform = transform

    def __len__(self): return len(self.indices)

    def __getitem__(self, i):
        img, label = self.base[self.indices[i]]
        if not hasattr(img, 'convert'):
            img = transforms.ToPILImage()(img)
        return self.transform(img), label


def load_split():
    split_json = os.path.join(DATA_ROOT, 'gtsrb', 'train_val_split.json')
    with open(split_json) as f:
        s = json.load(f)
    return s['train_indices'], s['val_indices']


def make_clean_loaders(transform_override=None):
    gtsrb = GTSRB(root=GTSRB_ROOT, split='train', download=False)
    tr_idx, va_idx = load_split()
    tr_t = transform_override or get_train_transform(IMG_SIZE)
    va_t = get_test_transform(IMG_SIZE)
    tr_ds = WrappedGTSRB(gtsrb, tr_idx, tr_t)
    va_ds = WrappedGTSRB(gtsrb, va_idx, va_t)
    tr_ldr = DataLoader(tr_ds, BATCH_SIZE, shuffle=True,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True)
    va_ldr = DataLoader(va_ds, BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    return tr_ldr, va_ldr


def make_augmix_loaders():
    gtsrb = GTSRB(root=GTSRB_ROOT, split='train', download=False)
    tr_idx, va_idx = load_split()
    preproc = get_preprocess(IMG_SIZE)

    class IdxDS(Dataset):
        def __init__(self, ds, idx):
            self.ds, self.idx = ds, idx
        def __len__(self): return len(self.idx)
        def __getitem__(self, i):
            img, lbl = self.ds[self.idx[i]]
            if not hasattr(img, 'convert'):
                img = transforms.ToPILImage()(img)
            return img, lbl

    tr_set = AugMixDataset(IdxDS(gtsrb, tr_idx), preproc, no_jsd=False)
    va_set = AugMixDataset(IdxDS(gtsrb, va_idx), preproc, no_jsd=True)
    tr_ldr = DataLoader(tr_set, BATCH_SIZE, shuffle=True,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True)
    va_ldr = DataLoader(va_set, BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    return tr_ldr, va_ldr


def make_corrupted_loader():
    csv_path = os.path.join(DATA_ROOT, 'gtsrb_train_corrupted', 'labels.csv')
    ds = CorruptedTrainDataset(csv_path, get_train_transform(IMG_SIZE))
    return DataLoader(ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                      pin_memory=PIN_MEMORY, drop_last=True)


def make_mixed_loader():
    """50% clean GTSRB + 50% corrupted — key fix for Stage 3."""
    gtsrb = GTSRB(root=GTSRB_ROOT, split='train', download=False)
    tr_idx, _ = load_split()
    clean_ds = WrappedGTSRB(gtsrb, tr_idx, get_train_transform(IMG_SIZE))

    csv_path = os.path.join(DATA_ROOT, 'gtsrb_train_corrupted', 'labels.csv')
    corr_ds  = CorruptedTrainDataset(csv_path, get_train_transform(IMG_SIZE))

    # Wrap corrupted to return (img, label) matching clean format
    class CorruptedCompat(Dataset):
        def __init__(self, ds): self.ds = ds
        def __len__(self): return len(self.ds)
        def __getitem__(self, i):
            img, label, deg_t, sev = self.ds[i]
            return img, label

    # Balance: repeat clean to match corrupted length
    n_corr = len(corr_ds)
    n_clean = len(clean_ds)
    repeats = max(1, n_corr // n_clean)
    from torch.utils.data import ConcatDataset as CD

    class RepeatedDS(Dataset):
        def __init__(self, ds, n): self.ds, self.n = ds, n
        def __len__(self): return self.n
        def __getitem__(self, i): return self.ds[i % len(self.ds)]

    balanced_clean = RepeatedDS(clean_ds, n_corr)
    mixed = CD([balanced_clean, CorruptedCompat(corr_ds)])
    return DataLoader(mixed, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                      pin_memory=PIN_MEMORY, drop_last=True)


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_loader(model, loader) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        imgs, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
        out = model(imgs)
        logits = out[0] if isinstance(out, (list, tuple)) else out
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)
    model.train()
    return correct / max(total, 1)


# ---------------------------------------------------------------------------
# STAGE 1: Backbone on clean data only
# ---------------------------------------------------------------------------
def train_stage1(model, run_name: str, epochs: int = 20, lr: float = 1e-4) -> float:
    log(f"[Stage1] {run_name}: backbone on clean GTSRB, {epochs} epochs")
    tr_ldr, va_ldr = make_clean_loaders()
    opt  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler() if USE_AMP else None
    best_val = 0.0
    out_path = os.path.join(MODELS_DIR, 'dccr_stage1_backbone.pth')
    log_csv  = os.path.join(LOGS_DIR, f'{run_name}_stage1.csv')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in tr_ldr:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            opt.zero_grad()
            if USE_AMP and scaler:
                with autocast():
                    out = model(imgs)
                    logits = out[0] if isinstance(out, (list, tuple)) else out
                    loss = F.cross_entropy(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
            else:
                out = model(imgs)
                logits = out[0] if isinstance(out, (list, tuple)) else out
                loss = F.cross_entropy(logits, labels)
                loss.backward(); opt.step()
            total_loss += loss.item()
        sch.step()
        val_acc = evaluate_loader(model, va_ldr)
        avg_loss = total_loss / len(tr_ldr)
        log(f"  [S1] Ep{epoch}/{epochs}: loss={avg_loss:.4f} val={val_acc:.4f}")
        write_csv_row(log_csv, [epoch, avg_loss, val_acc, sch.get_last_lr()[0]],
                      ['epoch', 'train_loss', 'val_acc', 'lr'])
        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model_state': model.state_dict(),
                        'val_acc': val_acc, 'epoch': epoch}, out_path)

    # Extend if below threshold
    if best_val < 0.97:
        log(f"  [S1] WARNING: best_val={best_val:.4f} < 0.97. Extending 5 epochs.")
        for epoch in range(epochs + 1, epochs + 6):
            model.train()
            for imgs, labels in tr_ldr:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                opt.zero_grad()
                out = model(imgs)
                logits = out[0] if isinstance(out, (list, tuple)) else out
                F.cross_entropy(logits, labels).backward()
                opt.step()
            val_acc = evaluate_loader(model, va_ldr)
            if val_acc > best_val:
                best_val = val_acc
                torch.save({'model_state': model.state_dict(),
                            'val_acc': val_acc, 'epoch': epoch}, out_path)
    if best_val < 0.95:
        log_err(f"  [S1] {run_name}: clean accuracy={best_val:.4f} < 0.95 after extension")

    log(f"  [S1] Done. Best val: {best_val:.4f}")
    return best_val


# ---------------------------------------------------------------------------
# STAGE 2: Freeze backbone, train FiLM + DCM on corrupted data
# ---------------------------------------------------------------------------
def train_stage2(model, run_name: str, epochs: int = 15,
                 lr: float = 5e-4) -> float:
    """
    Stage 2: Freeze backbone AND FiLM blocks. Train DCM only.
    Rationale: training FiLM without recognition loss caused NaN (unbounded
    diversity loss drove alphas to ±∞). DCM learns corruption-aware embeddings
    here; FiLM learns to use them in Stage 3 where l_rec anchors the features.
    """
    log(f"[Stage2] {run_name}: DCM-only training on corrupted data, {epochs} epochs")

    # Freeze backbone and FiLM blocks — only train DCM
    dcm_prefixes = ['dcm']
    for n, p in model.named_parameters():
        if any(n.startswith(pfx) for pfx in dcm_prefixes):
            p.requires_grad = True
        else:
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    log(f"  [S2] Trainable params (DCM only): {n_trainable:,}")

    if n_trainable == 0:
        log(f"  [S2] No DCM params found (model may not have DCM). Skipping.")
        for p in model.parameters():
            p.requires_grad = True
        return 0.0

    corr_ldr = make_corrupted_loader()
    _, va_ldr = make_clean_loaders()

    # DCM-only loss: classification + severity, no diversity (FiLM frozen)
    criterion = DCCRLoss(lambda_deg=0.5, lambda_sev=0.2,
                         lambda_dcl=0.0, lambda_div=0.0)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler() if USE_AMP else None
    best_dcm_loss = float('inf')
    out_path = os.path.join(MODELS_DIR, 'dccr_stage2_film.pth')
    log_csv  = os.path.join(LOGS_DIR, f'{run_name}_stage2.csv')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in corr_ldr:
            if len(batch) == 4:
                imgs, labels, deg_types, sevs = batch
            else:
                imgs, labels = batch[0], batch[1]
                deg_types = torch.zeros(imgs.size(0), dtype=torch.long)
                sevs = torch.zeros(imgs.size(0))
            imgs      = imgs.to(DEVICE)
            labels    = labels.to(DEVICE)
            deg_types = deg_types.to(DEVICE)
            sevs      = sevs.to(DEVICE)

            opt.zero_grad()
            if USE_AMP and scaler:
                with autocast():
                    out = model(imgs)
                    # out: (logits, type_logits, sev_raw, d)
                    if isinstance(out, (list, tuple)):
                        type_logits = out[1] if len(out) > 1 else None
                        sev_raw   = out[2] if len(out) > 2 else None
                    else:
                        type_logits = None; sev_raw = None
                    # Pass logits=None — backbone frozen, no recognition gradient
                    loss, info = criterion(None, type_logits, sev_raw,
                                          labels, deg_types, sevs)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                scaler.step(opt); scaler.update()
            else:
                out = model(imgs)
                if isinstance(out, (list, tuple)):
                    type_logits = out[1] if len(out) > 1 else None
                    sev_raw = out[2] if len(out) > 2 else None
                else:
                    type_logits = None; sev_raw = None
                loss, info = criterion(None, type_logits, sev_raw,
                                      labels, deg_types, sevs)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step()
            total_loss += loss.item()
        sch.step()
        val_acc = evaluate_loader(model, va_ldr)
        avg_loss = total_loss / len(corr_ldr)
        log(f"  [S2] Ep{epoch}/{epochs}: dcm_loss={avg_loss:.4f} val={val_acc:.4f}")
        write_csv_row(log_csv, [epoch, avg_loss, val_acc, sch.get_last_lr()[0]],
                      ['epoch', 'dcm_loss', 'val_acc', 'lr'])
        if avg_loss < best_dcm_loss:
            best_dcm_loss = avg_loss
            torch.save({'model_state': model.state_dict(),
                        'val_acc': val_acc, 'epoch': epoch,
                        'dcm_loss': avg_loss}, out_path)

    # Unfreeze all after stage 2
    for p in model.parameters():
        p.requires_grad = True
    log(f"  [S2] Done. Best DCM loss: {best_dcm_loss:.4f}")
    return best_dcm_loss


# ---------------------------------------------------------------------------
# STAGE 3: Full fine-tuning on mixed data, low LR
# ---------------------------------------------------------------------------
def train_stage3(model, run_name: str, epochs: int = 10,
                 lr: float = 1e-5, lambda_div: float = 0.05,
                 lambda_dcl: float = 0.5) -> float:
    log(f"[Stage3] {run_name}: full fine-tune on mixed data, {epochs} epochs, lr={lr}")

    for p in model.parameters():
        p.requires_grad = True

    mixed_ldr = make_mixed_loader()
    _, va_ldr = make_clean_loaders()
    criterion = DCCRLoss(lambda_deg=0.3, lambda_sev=0.1,
                         lambda_dcl=lambda_dcl, lambda_div=lambda_div)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-7)
    scaler = GradScaler() if USE_AMP else None
    best_val = 0.0
    out_path = os.path.join(MODELS_DIR, f'{run_name}.pth')
    log_csv  = os.path.join(LOGS_DIR, f'{run_name}_stage3.csv')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in mixed_ldr:
            imgs, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
            # Mixed loader: no corruption labels — fake them
            B = imgs.size(0)
            deg_types = torch.zeros(B, dtype=torch.long, device=DEVICE)
            sevs = torch.zeros(B, device=DEVICE)

            opt.zero_grad()
            if USE_AMP and scaler:
                with autocast():
                    out = model(imgs, return_film_params=True)
                    if len(out) == 5:
                        logits, type_logits, sev_raw, d, alphas = out
                    else:
                        logits, type_logits, sev_raw, d = out; alphas = []
                    loss, info = criterion(logits, type_logits, sev_raw,
                                          labels, deg_types, sevs, alphas=alphas)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
            else:
                out = model(imgs, return_film_params=True)
                if len(out) == 5:
                    logits, type_logits, sev_raw, d, alphas = out
                else:
                    logits, type_logits, sev_raw, d = out; alphas = []
                loss, info = criterion(logits, type_logits, sev_raw,
                                       labels, deg_types, sevs, alphas=alphas)
                loss.backward()
                opt.step()
            total_loss += loss.item()
        sch.step()
        val_acc = evaluate_loader(model, va_ldr)
        avg_loss = total_loss / len(mixed_ldr)
        log(f"  [S3] Ep{epoch}/{epochs}: loss={avg_loss:.4f} val={val_acc:.4f}")
        write_csv_row(log_csv, [epoch, avg_loss, val_acc, sch.get_last_lr()[0]],
                      ['epoch', 'train_loss', 'val_acc', 'lr'])
        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model_state': model.state_dict(),
                        'val_acc': val_acc, 'epoch': epoch}, out_path)

    # Critical check
    if best_val < 0.95:
        log_err(f"  [S3] Clean acc={best_val:.4f} < 0.95. Retrying with lr=5e-6.")
        # Reload stage2, retry with lower lr
        s2_path = os.path.join(MODELS_DIR, 'dccr_stage2_film.pth')
        if os.path.exists(s2_path):
            ckpt = torch.load(s2_path, map_location=DEVICE)
            model.load_state_dict(ckpt.get('model_state', ckpt), strict=False)
            return train_stage3(model, run_name, epochs=epochs,
                                lr=5e-6, lambda_div=lambda_div, lambda_dcl=lambda_dcl)

    log(f"  [S3] Done. Best val: {best_val:.4f}")
    if best_val < 0.95:
        log_err(f"  [S3] Still below 95% after retry. mCE check needed.")
    return best_val


# ---------------------------------------------------------------------------
# Three-stage DCCR training entry point
# ---------------------------------------------------------------------------
def train_dccr_three_stage(run_name: str, lambda_dcl: float = 0.5,
                            lambda_div: float = 0.1,
                            lambda_deg: float = 0.3):
    set_seeds(42)
    log(f"=== Three-stage training: {run_name} λ_dcl={lambda_dcl} ===")

    out_path = os.path.join(MODELS_DIR, f'{run_name}.pth')
    if os.path.exists(out_path):
        ckpt = torch.load(out_path, map_location='cpu')
        val_acc = ckpt.get('val_acc', 0.0)
        if val_acc >= 0.85:
            log(f"Skipping {run_name}: exists with val_acc={val_acc:.4f}")
            return val_acc
        log(f"Re-training {run_name}: existing val_acc={val_acc:.4f} < 0.85")

    model = build_model(run_name).to(DEVICE)

    # Stage 1: backbone on clean
    s2_path = os.path.join(MODELS_DIR, 'dccr_stage1_backbone.pth')
    if os.path.exists(s2_path):
        ckpt = torch.load(s2_path, map_location=DEVICE)
        model.load_state_dict(ckpt.get('model_state', ckpt), strict=False)
        s1_val = ckpt.get('val_acc', 0.0)
        log(f"  Loaded Stage1 backbone: val_acc={s1_val:.4f}")
    else:
        s1_val = train_stage1(model, run_name, epochs=20, lr=1e-4)

    # Stage 2: freeze backbone, train FiLM+DCM
    s2_film_path = os.path.join(MODELS_DIR, 'dccr_stage2_film.pth')
    if os.path.exists(s2_film_path) and run_name == 'dccr_proposed':
        ckpt = torch.load(s2_film_path, map_location=DEVICE)
        model.load_state_dict(ckpt.get('model_state', ckpt), strict=False)
        log(f"  Loaded Stage2 film: val_acc={ckpt.get('val_acc',0):.4f}")
    else:
        train_stage2(model, run_name, epochs=15, lr=5e-4)
        ckpt = torch.load(s2_film_path if os.path.exists(s2_film_path) else
                          os.path.join(MODELS_DIR, 'dccr_stage2_film.pth'),
                          map_location=DEVICE)
        model.load_state_dict(ckpt.get('model_state', ckpt), strict=False)

    # Stage 3: full fine-tune
    best_val = train_stage3(model, run_name, epochs=10, lr=1e-5,
                             lambda_div=lambda_div / 2, lambda_dcl=lambda_dcl)
    log(f"=== {run_name} complete. Best val: {best_val:.4f} ===")
    return best_val


# ---------------------------------------------------------------------------
# Standard training (baselines, SE, etc.)
# ---------------------------------------------------------------------------
def train_clean(run_name: str, model, epochs: int = 35, lr: float = 1e-4) -> float:
    set_seeds(42)
    tr_ldr, va_ldr = make_clean_loaders()
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler() if USE_AMP else None
    best_val = 0.0
    out_path = os.path.join(MODELS_DIR, f'{run_name}.pth')
    log_csv  = os.path.join(LOGS_DIR, f'{run_name}_train.csv')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in tr_ldr:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            opt.zero_grad()
            if USE_AMP and scaler:
                with autocast():
                    out = model(imgs)
                    logits = out[0] if isinstance(out, (list, tuple)) else out
                    loss = F.cross_entropy(logits, labels)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                out = model(imgs)
                logits = out[0] if isinstance(out, (list, tuple)) else out
                loss = F.cross_entropy(logits, labels)
                loss.backward(); opt.step()
            total_loss += loss.item()
        sch.step()
        val_acc = evaluate_loader(model, va_ldr)
        log(f"  {run_name} Ep{epoch}/{epochs}: loss={total_loss/len(tr_ldr):.4f} val={val_acc:.4f}")
        write_csv_row(log_csv, [epoch, total_loss/len(tr_ldr), val_acc,
                                 sch.get_last_lr()[0]],
                      ['epoch', 'train_loss', 'val_acc', 'lr'])
        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model_state': model.state_dict(),
                        'val_acc': val_acc, 'epoch': epoch}, out_path)
    log(f"  {run_name} done. Best val: {best_val:.4f}")
    return best_val


def train_augmix(run_name: str, model, epochs: int = 35, lr: float = 1e-4) -> float:
    set_seeds(42)
    tr_ldr, va_ldr = make_augmix_loaders()
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler() if USE_AMP else None
    best_val = 0.0
    out_path = os.path.join(MODELS_DIR, f'{run_name}.pth')
    log_csv  = os.path.join(LOGS_DIR, f'{run_name}_train.csv')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tr_ldr:
            if len(batch) == 4:
                clean, aug1, aug2, labels = batch
                clean, aug1, aug2 = clean.to(DEVICE), aug1.to(DEVICE), aug2.to(DEVICE)
            else:
                clean, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
                aug1 = aug2 = clean
            labels = labels.to(DEVICE)
            opt.zero_grad()
            if USE_AMP and scaler:
                with autocast():
                    all_imgs = torch.cat([clean, aug1, aug2])
                    out = model(all_imgs)
                    all_logits = out[0] if isinstance(out, (list, tuple)) else out
                    B = clean.size(0)
                    loss = F.cross_entropy(all_logits[:B], labels)
                    loss += jsd_loss(all_logits[:B], all_logits[B:2*B],
                                     all_logits[2*B:], lam=12.0)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                all_imgs = torch.cat([clean, aug1, aug2])
                out = model(all_imgs)
                all_logits = out[0] if isinstance(out, (list, tuple)) else out
                B = clean.size(0)
                loss = F.cross_entropy(all_logits[:B], labels)
                loss += jsd_loss(all_logits[:B], all_logits[B:2*B],
                                  all_logits[2*B:], lam=12.0)
                loss.backward(); opt.step()
            total_loss += loss.item()
        sch.step()
        val_acc = evaluate_loader(model, va_ldr)
        log(f"  {run_name} Ep{epoch}/{epochs}: loss={total_loss/len(tr_ldr):.4f} val={val_acc:.4f}")
        write_csv_row(log_csv, [epoch, total_loss/len(tr_ldr), val_acc,
                                 sch.get_last_lr()[0]],
                      ['epoch', 'train_loss', 'val_acc', 'lr'])
        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model_state': model.state_dict(),
                        'val_acc': val_acc, 'epoch': epoch}, out_path)
    log(f"  {run_name} done. Best val: {best_val:.4f}")
    return best_val


def train_augmax(run_name: str, model, epochs: int = 35, lr: float = 1e-4) -> float:
    set_seeds(42)
    tr_ldr, va_ldr = make_clean_loaders()
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler() if USE_AMP else None
    best_val = 0.0
    out_path = os.path.join(MODELS_DIR, f'{run_name}.pth')
    log_csv  = os.path.join(LOGS_DIR, f'{run_name}_train.csv')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in tr_ldr:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            aug_imgs = augmax_select(model, imgs, labels, DEVICE, n_candidates=4)
            opt.zero_grad()
            if USE_AMP and scaler:
                with autocast():
                    out = model(aug_imgs)
                    logits = out[0] if isinstance(out, (list, tuple)) else out
                    loss = F.cross_entropy(logits, labels)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                out = model(aug_imgs)
                logits = out[0] if isinstance(out, (list, tuple)) else out
                loss = F.cross_entropy(logits, labels)
                loss.backward(); opt.step()
            total_loss += loss.item()
        sch.step()
        val_acc = evaluate_loader(model, va_ldr)
        log(f"  {run_name} Ep{epoch}/{epochs}: loss={total_loss/len(tr_ldr):.4f} val={val_acc:.4f}")
        write_csv_row(log_csv, [epoch, total_loss/len(tr_ldr), val_acc,
                                 sch.get_last_lr()[0]],
                      ['epoch', 'train_loss', 'val_acc', 'lr'])
        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model_state': model.state_dict(),
                        'val_acc': val_acc, 'epoch': epoch}, out_path)
    log(f"  {run_name} done. Best val: {best_val:.4f}")
    return best_val


# ---------------------------------------------------------------------------
# Run registry
# ---------------------------------------------------------------------------
def _skip_if_good(run_name: str, threshold: float = 0.85) -> Optional[float]:
    p = os.path.join(MODELS_DIR, f'{run_name}.pth')
    if os.path.exists(p):
        ckpt = torch.load(p, map_location='cpu')
        val = ckpt.get('val_acc', 0.0)
        if val >= threshold:
            log(f"Skipping {run_name}: val_acc={val:.4f} >= {threshold}")
            return val
    return None


def run_training(run_name: str, force: bool = False):
    if not force:
        v = _skip_if_good(run_name)
        if v is not None:
            return v

    if run_name == 'baseline_clean':
        return train_clean(run_name, build_model(run_name))
    elif run_name == 'baseline_augmix':
        return train_augmix(run_name, build_model(run_name))
    elif run_name == 'baseline_augmax':
        return train_augmax(run_name, build_model(run_name))
    elif run_name == 'se_resnet50_augmix':
        return train_augmix(run_name, build_model(run_name))
    elif run_name == 'dcm_only':
        return train_dccr_three_stage(run_name, lambda_dcl=0.0, lambda_div=0.0)
    elif run_name in ('dccr_proposed', 'dccr_proposed_stage1',
                      'dccr_proposed_stage2', 'dccr_proposed_stage3'):
        return train_dccr_three_stage('dccr_proposed', lambda_dcl=0.5, lambda_div=0.1)
    elif run_name == 'dccr_no_dcm':
        return train_dccr_three_stage(run_name, lambda_dcl=0.5, lambda_div=0.1)
    elif run_name == 'dccr_no_dcl':
        return train_dccr_three_stage(run_name, lambda_dcl=0.0, lambda_div=0.1)
    elif run_name == 'dccr_stage2_only':
        return train_dccr_three_stage(run_name, lambda_dcl=0.5, lambda_div=0.1)
    elif run_name == 'dccr_stage3_only':
        return train_dccr_three_stage(run_name, lambda_dcl=0.5, lambda_div=0.1)
    elif run_name == 'dccr_lambda_0.1':
        return train_dccr_three_stage(run_name, lambda_dcl=0.1, lambda_div=0.1)
    elif run_name == 'dccr_lambda_0.3':
        return train_dccr_three_stage(run_name, lambda_dcl=0.3, lambda_div=0.1)
    elif run_name == 'dccr_lambda_1.0':
        return train_dccr_three_stage(run_name, lambda_dcl=1.0, lambda_div=0.1)
    else:
        log_err(f"Unknown run: {run_name}")
        sys.exit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=str, required=True)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--skip_if_exists', action='store_true')
    args = parser.parse_args()
    log(f"=== Starting run: {args.run} ===")
    best = run_training(args.run, force=args.force)
    log(f"=== Completed: {args.run}, best_val={best:.4f} ===")
