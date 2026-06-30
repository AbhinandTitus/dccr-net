import torch
import numpy as np, json, os, sys
from torchvision import transforms
from PIL import Image
from collections import defaultdict
sys.path.insert(0, '.')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GTSRB_C_DIR = 'data/gtsrb_c'
CORRUPTIONS = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur',
    'motion_blur','zoom_blur','snow','frost','fog','brightness','contrast',
    'elastic_transform','pixelate','jpeg_compression'
]
SEVERITIES = [1, 2, 3, 4, 5]

TF = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

from src.models import DCCRResNet50
model = DCCRResNet50(pretrained=False)

if os.path.exists('trained_models/dccr_final_proposed.pth'):
    ckpt = torch.load('trained_models/dccr_final_proposed.pth', map_location='cpu')
    print("[Oracle] Loading dccr_final_proposed.pth")
else:
    ckpt = torch.load('trained_models/dccr_proposed_v3.pth', map_location='cpu')
    print("[Oracle] Loading dccr_proposed_v3.pth (fallback)")

state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
model.load_state_dict(state, strict=True)
model = model.to(DEVICE).eval()

# Load index
with open(os.path.join(GTSRB_C_DIR, 'index.json')) as f:
    idx = json.load(f)
index_lookup = defaultdict(lambda: defaultdict(list))
path_key = 'path' if 'path' in idx[0] else 'filepath'
for e in idx:
    index_lookup[e['corruption_type']][e['severity']].append(
        (e[path_key], e['label'])
    )

def eval_batch(items, oracle_type_idx=None, oracle_sev=None):
    correct = total = 0
    for i in range(0, len(items), 256):
        batch = items[i:i+256]
        imgs, labels = [], []
        for path, lbl in batch:
            try: img = TF(Image.open(path).convert('RGB'))
            except: img = torch.zeros(3,64,64)
            imgs.append(img)
            labels.append(lbl)
        x = torch.stack(imgs).to(DEVICE)
        y = torch.tensor(labels).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast('cuda'):
            if oracle_type_idx is not None:
                ot = torch.tensor([oracle_type_idx]*len(imgs)).to(DEVICE)
                os_ = torch.tensor([float(oracle_sev)]*len(imgs), dtype=torch.float32).to(DEVICE)
                # Try oracle forward; fall back if model doesn't support it
                try:
                    out = model(x, oracle_deg_type=ot, oracle_sev=os_)
                except TypeError:
                    out = model(x)
            else:
                out = model(x)
            logits = out[0] if isinstance(out,(tuple,list)) else out
        correct += (logits.argmax(1)==y).sum().item()
        total   += len(labels)
    return correct / max(total, 1)

# Load baseline errors for mCE normalization
with open('results/raw/v3_full_results.json') as f:
    prev = json.load(f)

baseline_per_type_sev = prev.get('gtsrb_c_per_type_sev', {}).get('baseline_clean', {})
baseline_errs = {}
for ct in CORRUPTIONS:
    if ct in baseline_per_type_sev:
        errs = [1 - float(baseline_per_type_sev[ct].get(str(sv),
                           baseline_per_type_sev[ct].get(sv, 0)))
                for sv in SEVERITIES]
        baseline_errs[ct] = np.mean(errs)

print("=== ORACLE vs ESTIMATED (dccr_final_proposed) ===")
oracle_CEs = []
est_CEs    = []
results_per_ct = {}

for ct in CORRUPTIONS:
    ct_idx = CORRUPTIONS.index(ct)
    oracle_accs = []
    est_accs    = []
    for sv in SEVERITIES:
        items = index_lookup[ct][sv]
        if not items:
            continue
        # Use up to 2000 images per combination for speed
        items_sample = items[:2000]
        oa = eval_batch(items_sample, oracle_type_idx=ct_idx, oracle_sev=sv)
        ea = eval_batch(items_sample)
        oracle_accs.append(1 - oa)
        est_accs.append(1 - ea)

    if oracle_accs and baseline_errs.get(ct, 0) > 1e-6:
        oracle_CE = np.mean(oracle_accs) / baseline_errs[ct]
        est_CE    = np.mean(est_accs)    / baseline_errs[ct]
        oracle_CEs.append(oracle_CE)
        est_CEs.append(est_CE)
        results_per_ct[ct] = {'oracle_CE': oracle_CE, 'est_CE': est_CE}
        print(f"  {ct:<22}: oracle_CE={oracle_CE:.3f}  est_CE={est_CE:.3f}  "
              f"delta={est_CE-oracle_CE:+.3f}")

oracle_mCE = np.mean(oracle_CEs) if oracle_CEs else None
est_mCE    = np.mean(est_CEs) if est_CEs else None
gap        = (oracle_mCE - est_mCE) if oracle_mCE and est_mCE else None

print(f"\n  Oracle mCE:    {oracle_mCE:.4f}")
print(f"  Estimated mCE: {est_mCE:.4f}")
print(f"  Oracle gap (oracle - estimated): {gap:+.4f}")
if gap is not None:
    if gap < -0.01:
        print(f"  *** FiLM IS using d (oracle better by {-gap:.4f}) ***")
    elif gap > 0.01:
        print(f"  FiLM still not using d (oracle worse — investigate)")
    else:
        print(f"  Marginal conditioning ({gap:.4f})")

results_update = {
    'oracle_mCE_final': float(oracle_mCE) if oracle_mCE else None,
    'estimated_mCE_final': float(est_mCE) if est_mCE else None,
    'oracle_gap_final': float(gap) if gap else None,
    'per_corruption': {ct: {k: float(v) for k,v in vals.items()}
                       for ct, vals in results_per_ct.items()}
}
os.makedirs('results/raw', exist_ok=True)
with open('results/raw/oracle_final_results.json', 'w') as f:
    json.dump(results_update, f, indent=2)
print("\nSaved: results/raw/oracle_final_results.json")
