"""
Step 1: Regenerate fog and glass_blur corrupted training images.
Overwrites existing (broken) files in data/gtsrb_train_corrupted/.
Uses the fixed imagecorruptions library (numpy 2.0 + scikit-image patches already applied).
"""
import os, sys, re, numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool, cpu_count
sys.path.insert(0, '.')

CSV = 'data/gtsrb_train_corrupted/labels.csv'
GTSRB_ROOT = 'data/gtsrb'
IMG_SIZE = 64
N_WORKERS = max(1, cpu_count() - 2)

print(f"[RegenTrain] Workers: {N_WORKERS}")

# Load GTSRB train samples lookup (idx -> src_path)
from torchvision.datasets import GTSRB
gtsrb = GTSRB(root=GTSRB_ROOT, split='train', download=False)
samples = gtsrb._samples  # list of (path, label)
print(f"[RegenTrain] GTSRB train samples: {len(samples)}")

df = pd.read_csv(CSV)
# Only fog (type 9) and glass_blur (type 4)
target = df[df['corruption_type_idx'].isin([4, 9])].copy()
print(f"[RegenTrain] Target rows: {len(target)} (fog={len(df[df['corruption_type_idx']==9])}, glass_blur={len(df[df['corruption_type_idx']==4])})")

CORR_NAMES = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur',
    'motion_blur','zoom_blur','snow','frost','fog','brightness','contrast',
    'elastic_transform','pixelate','jpeg_compression'
]

def regen_one(args):
    fp, c_idx, sev, src_path = args
    from imagecorruptions import corrupt
    try:
        img = Image.open(src_path).convert('RGB')
        img_np = np.array(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
        corr_np = corrupt(img_np, corruption_number=c_idx, severity=sev)
        corr_img = Image.fromarray(corr_np.clip(0, 255).astype(np.uint8))
        corr_img.save(fp, 'JPEG', quality=95)
        return ('ok', fp)
    except Exception as e:
        return ('fail', fp, str(e))

jobs = []
for _, row in target.iterrows():
    fp = str(row['filepath'])
    c_idx = int(row['corruption_type_idx'])
    sev_raw = float(row['severity_normalized'])
    # severity_normalized = sev/5.0, recover integer severity
    sev = max(1, min(5, round(sev_raw * 5)))
    # recover original GTSRB index from filename: {idx:06d}_{c}_{s}.jpg
    m = re.match(r'.*/(\d+)_\d+_\d+\.jpg', fp)
    if not m:
        continue
    gtsrb_idx = int(m.group(1))
    if gtsrb_idx >= len(samples):
        continue
    src_path = samples[gtsrb_idx][0]
    jobs.append((fp, c_idx, sev, src_path))

print(f"[RegenTrain] Jobs to run: {len(jobs)}")

ok = fail = 0
with Pool(N_WORKERS) as pool:
    for i, res in enumerate(pool.imap_unordered(regen_one, jobs, chunksize=50)):
        if res[0] == 'ok':
            ok += 1
        else:
            fail += 1
        if (i + 1) % 1000 == 0:
            print(f"  Progress: {i+1}/{len(jobs)}  ok={ok}  fail={fail}")

print(f"\n[RegenTrain] Done: ok={ok}, fail={fail}")

# Verify: sample 10 fog images, check pixel mean differs from source by > 5
print("\n[RegenTrain] Verification (10 fog, 10 glass_blur):")
from torchvision.datasets import GTSRB as _GTSRB
gtsrb2 = _GTSRB(root=GTSRB_ROOT, split='train', download=False)
samps = gtsrb2._samples

fog_sample = df[df['corruption_type_idx'] == 9].head(10)
glass_sample = df[df['corruption_type_idx'] == 4].head(10)

all_pass = True
for label, rows in [('fog', fog_sample), ('glass_blur', glass_sample)]:
    diffs = []
    for _, row in rows.iterrows():
        fp = str(row['filepath'])
        m = re.match(r'.*/(\d+)_\d+_\d+\.jpg', fp)
        if not m: continue
        idx = int(m.group(1))
        src_path = samps[idx][0]
        try:
            curr = np.array(Image.open(fp).convert('RGB').resize((64,64)))
            src = np.array(Image.open(src_path).convert('RGB').resize((64,64)))
            diff = abs(float(curr.mean()) - float(src.mean()))
            diffs.append(diff)
        except Exception as e:
            print(f"  WARNING: {fp}: {e}")
    if diffs:
        avg_diff = sum(diffs) / len(diffs)
        pass_count = sum(1 for d in diffs if d > 5)
        print(f"  {label}: mean_diff={avg_diff:.2f}  pass(>5)={pass_count}/{len(diffs)}")
        if pass_count < len(diffs) * 0.8:
            all_pass = False
            print(f"  WARNING: {label} regeneration may have failed!")

if all_pass:
    print("\n[RegenTrain] STEP 1 PASSED: fog and glass_blur training images regenerated.")
else:
    print("\n[RegenTrain] STEP 1 WARNING: some images may not be corrupted. Check above.")
