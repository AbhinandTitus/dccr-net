import numpy as np
from PIL import Image
from imagecorruptions import corrupt
import os, glob, json

print("=== VERIFYING DATA BUG ===")

# Check that the corruption library works
test_img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
for ct in ['fog', 'glass_blur']:
    means = []
    for sev in [1, 2, 3, 4, 5]:
        out = corrupt(test_img.copy(), corruption_name=ct, severity=sev)
        means.append(float(out.mean()))
    max_diff = max(means) - min(means)
    print(f"{ct}: severity means={[f'{m:.1f}' for m in means]}, "
          f"max_diff={max_diff:.2f}")
    if max_diff < 1.0:
        print(f"  BUG CONFIRMED: {ct} corruption not working")
    else:
        print(f"  OK: {ct} corruption working")

# Check existing files
for ct in ['fog', 'glass_blur']:
    path_pattern = f"data/gtsrb_c/{ct}/severity_*/00001_*.jpg"
    files = sorted(glob.glob(path_pattern))[:5]
    if not files:
        # Also try the 'path' key format from index
        path_pattern2 = f"data/gtsrb_c/{ct}/severity_*/*.jpg"
        files = sorted(glob.glob(path_pattern2))[:5]
    if files:
        arrays = [np.array(Image.open(f).convert('RGB')) for f in files]
        means = [a.mean() for a in arrays]
        print(f"\nExisting {ct} files (first 5 across severities):")
        print(f"  Files: {[os.path.basename(f) for f in files]}")
        print(f"  Means: {[f'{m:.1f}' for m in means]}")
        if max(means) - min(means) < 2.0:
            print(f"  BUG CONFIRMED IN FILES: all same value")
        else:
            print(f"  Files look OK: values differ across severities")
    else:
        print(f"\nNo files found for {ct}")

# Also check index.json for fog/glass_blur entry count and path key
idx_path = "data/gtsrb_c/index.json"
if os.path.exists(idx_path):
    with open(idx_path) as f:
        idx = json.load(f)
    for ct in ['fog', 'glass_blur']:
        entries = [e for e in idx if e.get('corruption_type') == ct]
        print(f"\nIndex entries for {ct}: {len(entries)}")
        if entries:
            # Check path key
            sample = entries[0]
            path_key = 'path' if 'path' in sample else 'filepath'
            print(f"  Path key used: '{path_key}'")
            print(f"  Sample entry: {sample}")
        else:
            print(f"  No entries found in index!")

print("\n=== VERIFICATION COMPLETE ===")
