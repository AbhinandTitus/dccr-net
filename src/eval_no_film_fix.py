"""
Quick targeted mCE eval for dccr_proposed_v3.pth (the 'no_film_fix' ablation).
Run AFTER eval_v3.py completes, to patch the dccr_no_film_fix result in v3_full_results.json.
"""
import torch, torch.nn.functional as F
import numpy as np, json, os, sys
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from collections import defaultdict
sys.path.insert(0, '.')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GTSRB_C_DIR = 'data/gtsrb_c'
CORRUPTION_TYPES = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur',
    'motion_blur','zoom_blur','snow','frost','fog','brightness','contrast',
    'elastic_transform','pixelate','jpeg_compression'
]
SEVERITIES = [1, 2, 3, 4, 5]

TF = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

from src.models import DCCRResNet50
model = DCCRResNet50(pretrained=False)
ckpt = torch.load('trained_models/dccr_proposed_v3.pth', map_location='cpu')
state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
model.load_state_dict(state, strict=True)
model = model.to(DEVICE).eval()
print(f"[NoFilmFix] Loaded dccr_proposed_v3.pth on {DEVICE}")

# Load index
with open(os.path.join(GTSRB_C_DIR, 'index.json')) as f:
    gtsrb_c_index = json.load(f)

index_lookup = defaultdict(lambda: defaultdict(list))
for entry in gtsrb_c_index:
    ct = entry['corruption_type']
    sv = entry['severity']
    index_lookup[ct][sv].append((entry['path'], entry['label']))

def eval_accuracy(model, items):
    correct = total = 0
    for i in range(0, len(items), 256):
        batch = items[i:i+256]
        imgs, labels = [], []
        for path, lbl in batch:
            try:
                img = TF(Image.open(path).convert('RGB'))
            except:
                img = torch.zeros(3, 64, 64)
            imgs.append(img)
            labels.append(lbl)
        x = torch.stack(imgs).to(DEVICE)
        y = torch.tensor(labels).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast('cuda'):
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
        correct += (logits.argmax(1) == y).sum().item()
        total += len(labels)
    return correct / max(total, 1)

print("[NoFilmFix] Running GTSRB-C evaluation (15 types x 5 severities)...")
per_type_sev = {}
for ct in CORRUPTION_TYPES:
    per_type_sev[ct] = {}
    for sv in SEVERITIES:
        items = index_lookup[ct][sv]
        if not items:
            per_type_sev[ct][sv] = None
            continue
        acc = eval_accuracy(model, items)
        per_type_sev[ct][sv] = acc
    errs = [1 - per_type_sev[ct].get(sv, 0) for sv in SEVERITIES if per_type_sev[ct].get(sv) is not None]
    print(f"  {ct:<22}: mean_err={np.mean(errs):.4f}")

# Load current results to get baseline_clean errors for normalization
with open('results/raw/v3_full_results.json') as f:
    results = json.load(f)

baseline_clean = results.get('gtsrb_c_per_type_sev', {}).get('baseline_clean', {})
if not baseline_clean:
    print("WARNING: baseline_clean per_type_sev not found in results. Cannot compute mCE.")
    mCE_val = None
else:
    CE_per_type = []
    for ct in CORRUPTION_TYPES:
        if ct not in baseline_clean:
            continue
        bc_errs = [1 - float(baseline_clean[ct].get(str(sv), baseline_clean[ct].get(sv, 0)))
                   for sv in SEVERITIES]
        bc_mean = np.mean(bc_errs)
        if bc_mean < 1e-6:
            continue
        m_errs = [1 - per_type_sev[ct].get(sv, 0) for sv in SEVERITIES
                  if per_type_sev[ct].get(sv) is not None]
        m_mean = np.mean(m_errs) if m_errs else None
        if m_mean is not None:
            CE_per_type.append(m_mean / bc_mean)
    mCE_val = np.mean(CE_per_type) if CE_per_type else None

print(f"\n[NoFilmFix] dccr_no_film_fix (dccr_proposed_v3) mCE = {mCE_val:.4f}" if mCE_val else "mCE: N/A")

# Patch v3_full_results.json
if mCE_val is not None:
    results['mCE']['dccr_no_film_fix'] = float(mCE_val)
    if 'gtsrb_c_per_type_sev' in results:
        results['gtsrb_c_per_type_sev']['dccr_no_film_fix'] = {
            ct: {str(sv): float(per_type_sev[ct][sv]) if per_type_sev[ct].get(sv) is not None else 0.0
                 for sv in SEVERITIES}
            for ct in CORRUPTION_TYPES
        }
    if 'sev_curves' in results and 'dccr_no_film_fix' in results['sev_curves']:
        # Recompute sev curves
        sev_curves = {}
        for sv in SEVERITIES:
            accs = [per_type_sev[ct].get(sv) for ct in CORRUPTION_TYPES
                    if per_type_sev[ct].get(sv) is not None]
            sev_curves[str(sv)] = float(np.mean(accs)) if accs else None
        results['sev_curves']['dccr_no_film_fix'] = sev_curves

    with open('results/raw/v3_full_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("[NoFilmFix] Patched results/raw/v3_full_results.json with correct dccr_no_film_fix mCE")
    augmix = results['mCE'].get('baseline_augmix', 1.0)
    gap = augmix - mCE_val
    print(f"  baseline_augmix mCE: {augmix:.4f}")
    print(f"  dccr_no_film_fix mCE: {mCE_val:.4f}")
    print(f"  FiLM fix contribution (gap): {gap - (augmix - results['mCE'].get('dccr_final_proposed', 1.0)):+.4f}")
    print(f"  dccr_final_proposed mCE: {results['mCE'].get('dccr_final_proposed', 'N/A')}")
