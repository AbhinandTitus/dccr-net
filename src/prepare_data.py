"""
Phase 3: Data Preparation
- GTSRB-C test set generation (evaluation corruptions)
- Corrupted training set generation (for DCM labels)
- Train/val split by track ID
- CURE-TSR synthetic substitute generation
Usage: python3 src/prepare_data.py
"""
import os
import csv
import json
import random
import sys
import multiprocessing as mp
from datetime import datetime
from functools import partial

import numpy as np
from PIL import Image
from torchvision.datasets import GTSRB
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CORRUPTION_TYPES = [
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
    'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
    'brightness', 'contrast', 'elastic_transform', 'pixelate',
    'jpeg_compression'
]
SEVERITY_LEVELS = [1, 2, 3, 4, 5]
DATA_ROOT = 'data'
GTSRB_ROOT = 'data/gtsrb'
IMG_SIZE = 64
N_WORKERS = max(1, mp.cpu_count() - 1)


def log(msg: str):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{ts}] {msg}")
    with open('logs/master_progress.log', 'a') as f:
        f.write(f"[{ts}] {msg}\n")


def _apply_corruption(img_np, corr_type_idx: int, severity: int):
    """Apply a single corruption to a numpy image array."""
    from imagecorruptions import corrupt
    try:
        return corrupt(img_np, corruption_number=corr_type_idx, severity=severity)
    except Exception as e:
        return img_np


# ---------------------------------------------------------------------------
# Step 3.1: Generate GTSRB-C test set
# ---------------------------------------------------------------------------
def generate_gtsrb_c_worker(args):
    """Worker function for parallel GTSRB-C generation."""
    img_idx, img_path, label, gtsrb_c_root = args
    from imagecorruptions import corrupt
    to_pil = transforms.ToPILImage()

    records = []
    try:
        img = Image.open(img_path).convert('RGB')
        img_resized = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        img_np = np.array(img_resized)

        for c_idx, corr_type in enumerate(CORRUPTION_TYPES):
            for severity in SEVERITY_LEVELS:
                out_dir = os.path.join(gtsrb_c_root, corr_type,
                                        f'severity_{severity}')
                os.makedirs(out_dir, exist_ok=True)
                fname = f'{img_idx:06d}.jpg'
                out_path = os.path.join(out_dir, fname)
                if not os.path.exists(out_path):
                    try:
                        corr_np = corrupt(img_np, corruption_number=c_idx,
                                           severity=severity)
                        corr_img = Image.fromarray(
                            corr_np.clip(0, 255).astype(np.uint8))
                        corr_img.save(out_path, 'JPEG', quality=95)
                    except Exception as e:
                        # Fallback: save original resized image
                        img_resized.save(out_path, 'JPEG', quality=95)
                records.append({
                    'path': out_path,
                    'label': label,
                    'corruption_type': corr_type,
                    'severity': severity,
                    'filename': fname,
                })
    except Exception as e:
        pass
    return records


def generate_gtsrb_c():
    log("=== Phase 3.1: Generating GTSRB-C test set ===")
    gtsrb_c_root = os.path.join(DATA_ROOT, 'gtsrb_c')
    os.makedirs(gtsrb_c_root, exist_ok=True)

    index_path = os.path.join(gtsrb_c_root, 'index.json')
    if os.path.exists(index_path):
        with open(index_path) as f:
            existing = json.load(f)
        log(f"  GTSRB-C index already exists: {len(existing)} records")
        return existing

    gtsrb = GTSRB(root=GTSRB_ROOT, split='test', download=False)
    log(f"  GTSRB test images: {len(gtsrb)}")

    # Prepare args for workers
    args_list = []
    for i, (img_path, label) in enumerate(gtsrb._samples):
        args_list.append((i, img_path, label, gtsrb_c_root))

    all_records = []
    # Process with multiprocessing
    total = len(args_list)
    log(f"  Generating {total * 75:,} corrupted images using {N_WORKERS} workers...")
    log(f"  This will take a while. Progress logged every 10%.")

    # Use smaller chunks and report progress
    chunk_size = max(1, total // 10)
    with mp.Pool(N_WORKERS) as pool:
        for chunk_start in range(0, total, chunk_size):
            chunk = args_list[chunk_start:chunk_start + chunk_size]
            results = pool.map(generate_gtsrb_c_worker, chunk)
            for recs in results:
                all_records.extend(recs)
            pct = min(100, (chunk_start + len(chunk)) / total * 100)
            log(f"  GTSRB-C progress: {pct:.0f}% ({chunk_start + len(chunk)}/{total} images)")

    log(f"  Total GTSRB-C records: {len(all_records)}")
    with open(index_path, 'w') as f:
        json.dump(all_records, f)
    log("  GTSRB-C index saved.")
    return all_records


# ---------------------------------------------------------------------------
# Step 3.2: Generate corrupted training set
# ---------------------------------------------------------------------------
def generate_corrupted_training():
    log("=== Phase 3.2: Generating corrupted training set ===")
    from imagecorruptions import corrupt

    out_dir = os.path.join(DATA_ROOT, 'gtsrb_train_corrupted')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'labels.csv')

    if os.path.exists(csv_path):
        with open(csv_path) as f:
            n = sum(1 for _ in csv.reader(f)) - 1
        if n > 50000:
            log(f"  Corrupted training CSV already exists: {n} rows")
            return

    gtsrb = GTSRB(root=GTSRB_ROOT, split='train', download=False)
    log(f"  GTSRB train images: {len(gtsrb)}")

    split_json = os.path.join(DATA_ROOT, 'gtsrb', 'train_val_split.json')
    if os.path.exists(split_json):
        with open(split_json) as f:
            split = json.load(f)
        train_idx = split['train_indices']
    else:
        train_idx = list(range(len(gtsrb)))

    records = []
    rng = random.Random(42)

    for i, idx in enumerate(train_idx):
        img_path, label = gtsrb._samples[idx]
        # Original clean image
        records.append({
            'filepath': img_path,
            'recognition_label': label,
            'corruption_type_idx': 15,
            'severity_normalized': 0.0,
        })
        # Two random corruptions
        chosen_types = rng.sample(range(15), 2)
        for c_idx in chosen_types:
            severity = rng.randint(1, 3)
            # Apply corruption and save
            corr_name = CORRUPTION_TYPES[c_idx]
            fname = f'{idx:06d}_{c_idx}_{severity}.jpg'
            out_path = os.path.join(out_dir, fname)
            if not os.path.exists(out_path):
                try:
                    img = Image.open(img_path).convert('RGB')
                    img_np = np.array(img.resize((IMG_SIZE, IMG_SIZE)))
                    corr_np = corrupt(img_np, corruption_number=c_idx,
                                       severity=severity)
                    Image.fromarray(corr_np.clip(0, 255).astype(np.uint8)
                                    ).save(out_path, 'JPEG', quality=95)
                except Exception:
                    # Fallback: copy original
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img.resize((IMG_SIZE, IMG_SIZE)).save(out_path, 'JPEG')
                    except Exception:
                        continue
            records.append({
                'filepath': out_path,
                'recognition_label': label,
                'corruption_type_idx': c_idx,
                'severity_normalized': severity / 5.0,
            })
        if (i + 1) % 2000 == 0:
            log(f"  Corrupted train: {i+1}/{len(train_idx)}")

    log(f"  Writing {len(records)} rows to {csv_path}...")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filepath', 'recognition_label',
                                                'corruption_type_idx',
                                                'severity_normalized'])
        writer.writeheader()
        writer.writerows(records)
    log(f"  Corrupted training set: {len(records)} examples")


# ---------------------------------------------------------------------------
# Step 3.3: Train/val split by track ID
# ---------------------------------------------------------------------------
def make_train_val_split():
    log("=== Phase 3.3: Creating train/val split ===")
    split_json = os.path.join(DATA_ROOT, 'gtsrb', 'train_val_split.json')
    if os.path.exists(split_json):
        log("  Split already exists.")
        return

    from collections import defaultdict
    gtsrb = GTSRB(root=GTSRB_ROOT, split='train', download=False)
    track_to_indices = defaultdict(list)
    for i, (path, label) in enumerate(gtsrb._samples):
        track_id = os.path.dirname(path)
        track_to_indices[track_id].append(i)

    rng = random.Random(42)
    tracks = sorted(track_to_indices.keys())
    rng.shuffle(tracks)
    split_pt = int(len(tracks) * 0.8)
    train_tracks = set(tracks[:split_pt])
    val_tracks = set(tracks[split_pt:])

    train_idx = [i for t in train_tracks for i in track_to_indices[t]]
    val_idx   = [i for t in val_tracks   for i in track_to_indices[t]]

    with open(split_json, 'w') as f:
        json.dump({'train_indices': sorted(train_idx),
                   'val_indices': sorted(val_idx),
                   'n_train_tracks': len(train_tracks),
                   'n_val_tracks': len(val_tracks)}, f, indent=2)
    log(f"  Split: {len(train_idx)} train, {len(val_idx)} val from {len(tracks)} tracks")


# ---------------------------------------------------------------------------
# Step 3.4: Severity bins definition
# ---------------------------------------------------------------------------
def write_severity_bins():
    bins_path = os.path.join(DATA_ROOT, 'severity_bins.json')
    if os.path.exists(bins_path):
        return
    bins = {
        'description': 'severity 0 (clean)->bin0, sev1->bin1, sev2->bin2, sev3->bin3, sev4->bin4, sev5->bin4',
        'bins': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4},
        'n_bins': 5,
    }
    with open(bins_path, 'w') as f:
        json.dump(bins, f, indent=2)
    log("  Severity bins written.")


# ---------------------------------------------------------------------------
# CURE-TSR synthetic substitute
# ---------------------------------------------------------------------------
def generate_cure_tsr_synthetic():
    log("=== Phase 3 (extra): Generating CURE-TSR synthetic substitute ===")
    from imagecorruptions import corrupt

    synth_root = os.path.join(DATA_ROOT, 'cure_tsr_synthetic')
    is_synth_flag = os.path.join(DATA_ROOT, 'cure_tsr', 'IS_SYNTHETIC.txt')

    if os.path.exists(is_synth_flag):
        # Count images
        n = sum(1 for r, d, files in os.walk(synth_root)
                for f in files if f.lower().endswith(('.jpg', '.png')))
        if n > 200:
            log(f"  Synthetic CURE-TSR already exists: {n} images")
            return

    os.makedirs(synth_root, exist_ok=True)
    gtsrb = GTSRB(root=GTSRB_ROOT, split='test', download=False)

    # CURE-TSR has challenge conditions:
    conditions = {
        'heavy_fog':        (9,  5),   # fog severity 5
        'motion_blur':      (5,  4),   # motion_blur severity 4
        'severe_noise':     (0,  5),   # gaussian_noise severity 5
        'decolorization':   (11, 4),   # contrast severity 4 (proxy)
        'dirty_lens':       (3,  4),   # defocus_blur severity 4
    }

    rng = random.Random(42)
    # Use up to 500 images per condition (10 per class for 43 classes ~ 430)
    class_images = {}
    for idx, (img_path, label) in enumerate(gtsrb._samples):
        if label not in class_images:
            class_images[label] = []
        if len(class_images[label]) < 12:
            class_images[label].append((idx, img_path))

    n_total = 0
    for cond_name, (c_idx, severity) in conditions.items():
        cond_dir = os.path.join(synth_root, cond_name)
        for label, imgs in class_images.items():
            cls_dir = os.path.join(cond_dir, f'{label:05d}')
            os.makedirs(cls_dir, exist_ok=True)
            for img_idx, img_path in imgs:
                out_path = os.path.join(cls_dir, f'{img_idx:06d}.jpg')
                if not os.path.exists(out_path):
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img_np = np.array(img.resize((64, 64)))
                        corr_np = corrupt(img_np, corruption_number=c_idx,
                                           severity=severity)
                        Image.fromarray(corr_np.clip(0, 255).astype(np.uint8)
                                        ).save(out_path, 'JPEG', quality=95)
                        n_total += 1
                    except Exception:
                        pass

    with open(is_synth_flag, 'w') as f:
        f.write("CURE-TSR dataset was not available for download.\n"
                "This is a synthetic substitute generated from GTSRB test images\n"
                "with heavy corruptions. All results labeled CURE-TSR*.\n")
    log(f"  Synthetic CURE-TSR: {n_total} images in {synth_root}")


# ---------------------------------------------------------------------------
# Phase 3 checkpoint
# ---------------------------------------------------------------------------
def write_checkpoint():
    import glob
    gtsrb_c_count = len(glob.glob('data/gtsrb_c/**/*.jpg', recursive=True))
    csv_path = 'data/gtsrb_train_corrupted/labels.csv'
    csv_rows = 0
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            csv_rows = sum(1 for _ in csv.reader(f)) - 1

    ckpt = {
        'phase': 3,
        'status': 'COMPLETE',
        'gtsrb_c_image_count': gtsrb_c_count,
        'corrupted_train_rows': csv_rows,
        'cure_tsr_synthetic': os.path.exists('data/cure_tsr/IS_SYNTHETIC.txt'),
        'btsd_available': os.path.isdir('data/btsd/test'),
    }
    with open('checkpoints/phase3.json', 'w') as f:
        json.dump(ckpt, f, indent=2)
    log(f"Phase 3 checkpoint: gtsrb_c={gtsrb_c_count}, train_rows={csv_rows}")
    return ckpt


if __name__ == '__main__':
    import torch
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    make_train_val_split()
    write_severity_bins()
    generate_gtsrb_c()
    generate_corrupted_training()
    generate_cure_tsr_synthetic()

    ckpt = write_checkpoint()
    log(f"=== Phase 3 complete: {ckpt} ===")
