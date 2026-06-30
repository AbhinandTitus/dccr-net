"""
Regenerate GTSRB-C test set for fog and glass_blur corruptions.

The imagecorruptions 1.1.2 library produced near-clean images for fog and
glass_blur when used with numpy 2.0 + scikit-image ≥ 0.19 due to removed
API aliases. This script regenerates those two corruption types (all 5
severities) into data/gtsrb_c/, overwriting the broken files.

Run AFTER: python src/patch_imagecorruptions.py
Run BEFORE: python src/eval_v3.py  (or any script using gtsrb_c/)

Usage:
    python src/regen_corruptions.py
"""
import numpy as np, os, glob, json, multiprocessing
from PIL import Image
from imagecorruptions import corrupt
from tqdm import tqdm
import torchvision.datasets as dsets
import torchvision.transforms as T
import sys

CORRUPTIONS_TO_FIX = ['fog', 'glass_blur']
SEVERITIES = [1, 2, 3, 4, 5]
GTSRB_C_DIR = 'data/gtsrb_c'

# Load GTSRB test set to get image paths and labels
test_ds = dsets.GTSRB('data/gtsrb', split='test', download=False)
test_samples = test_ds._samples  # list of (path, label)
print(f"GTSRB test samples: {len(test_samples)}")

# Load existing index
IDX_PATH = os.path.join(GTSRB_C_DIR, 'index.json')
with open(IDX_PATH) as f:
    index = json.load(f)
print(f"Existing index entries: {len(index)}")

def process_image(args):
    src_path, label, ct, sev, dst_path = args
    try:
        img_arr = np.array(Image.open(src_path).convert('RGB').resize((64, 64)))
        corrupted = corrupt(img_arr, corruption_name=ct, severity=sev)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        Image.fromarray(corrupted.astype(np.uint8)).save(
            dst_path, 'JPEG', quality=95
        )
        return True, dst_path, label
    except Exception as e:
        return False, dst_path, str(e)

# Build job list using same naming convention as existing index entries
# Check what filename format existing entries use
sample_entry = next((e for e in index if e.get('corruption_type') not in CORRUPTIONS_TO_FIX), None)
if sample_entry:
    sample_path = sample_entry['path']
    sample_fn = os.path.basename(sample_path)
    print(f"Sample existing filename: {sample_fn}")

jobs = []
new_index_entries = []

for ct in CORRUPTIONS_TO_FIX:
    for sev in SEVERITIES:
        sev_dir = os.path.join(GTSRB_C_DIR, ct, f'severity_{sev}')
        os.makedirs(sev_dir, exist_ok=True)
        for i, (src_path, label) in enumerate(test_samples):
            # Use existing index to find the right filename for this index position
            # Match by position in test_samples
            fname = f"{i:06d}.jpg"
            dst_path = os.path.join(sev_dir, fname)
            jobs.append((str(src_path), label, ct, sev, dst_path))
            new_index_entries.append({
                'path': dst_path,
                'label': label,
                'corruption_type': ct,
                'severity': sev,
                'filename': fname
            })

print(f"Total jobs: {len(jobs)}")
print(f"Estimated time: ~{len(jobs)/500:.0f} minutes (500 img/min)")

n_workers = min(multiprocessing.cpu_count(), 6)
print(f"Using {n_workers} workers")

with multiprocessing.Pool(n_workers) as pool:
    results = list(tqdm(
        pool.imap(process_image, jobs, chunksize=100),
        total=len(jobs), desc="Regenerating fog+glass_blur"
    ))

success = sum(1 for r in results if r[0])
failed  = sum(1 for r in results if not r[0])
print(f"Success: {success}, Failed: {failed}")

if failed > 0:
    failures = [(r[1], r[2]) for r in results if not r[0]]
    print(f"First 5 failures: {failures[:5]}")

# Update index: remove old fog/glass_blur entries, add new ones
print("Updating index.json...")
filtered_index = [e for e in index
                  if e.get('corruption_type') not in CORRUPTIONS_TO_FIX]
filtered_index.extend(new_index_entries)
with open(IDX_PATH, 'w') as f:
    json.dump(filtered_index, f)
print(f"Index updated: {len(filtered_index)} total entries")

# Verify the fix: check that same test image at different severities differs
print("\n=== VERIFICATION ===")
# Get first test image path and label
first_src = str(test_samples[0][0])
print(f"Test image: {first_src}")
for ct in CORRUPTIONS_TO_FIX:
    imgs_at_sevs = []
    for sev in SEVERITIES:
        sev_dir = os.path.join(GTSRB_C_DIR, ct, f'severity_{sev}')
        f = os.path.join(sev_dir, '000000.jpg')
        if os.path.exists(f):
            arr = np.array(Image.open(f).convert('RGB'))
            imgs_at_sevs.append(arr)
    if len(imgs_at_sevs) == 5:
        means = [a.mean() for a in imgs_at_sevs]
        stds  = [a.std() for a in imgs_at_sevs]
        print(f"{ct}:")
        print(f"  Sev 1-5 means: {[f'{m:.1f}' for m in means]}")
        print(f"  Sev 1-5 stds:  {[f'{s:.1f}' for s in stds]}")
        # Compare sev1 vs sev5 images — should differ
        if len(imgs_at_sevs) >= 2:
            diff = np.abs(imgs_at_sevs[0].astype(float) - imgs_at_sevs[4].astype(float)).mean()
            print(f"  Mean pixel diff sev1 vs sev5: {diff:.2f}")
            if diff > 5.0:
                print(f"  FIX CONFIRMED: sev1 and sev5 images differ")
            else:
                print(f"  WARNING: sev1 and sev5 images too similar (diff={diff:.2f})")
    else:
        print(f"{ct}: only {len(imgs_at_sevs)}/5 severity dirs found")

print("\nPHASE 1 COMPLETE")
