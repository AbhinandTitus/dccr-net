"""
Steps 4+5: Oracle eval + targeted evaluation of dccr_v5_final.pth.
- Runs mCE on GTSRB-C (15 types x 5 severities)
- Runs DCM per-type accuracy
- Runs oracle evaluation
- Patches v3_full_results.json with dccr_v5_final data
- Rebuilds gtsrb_c_results.json, clean_results.json, oracle_results.json
- Rebuilds paper package
- Prints final summary
"""
import torch, torch.nn.functional as F
import numpy as np, pandas as pd, json, os, sys
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import GTSRB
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
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

from src.models import DCCRResNet50
model = DCCRResNet50(pretrained=False)
ckpt = torch.load('trained_models/dccr_v5_final.pth', map_location='cpu')
state = ckpt['model_state'] if 'model_state' in ckpt else ckpt
model.load_state_dict(state, strict=True)
model = model.to(DEVICE).eval()
print(f"[V5Eval] Loaded dccr_v5_final.pth on {DEVICE}")

# Clean val accuracy
val_tf = TF
val_ds = GTSRB('data/gtsrb', split='test', transform=val_tf)
val_ld = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

c = t = 0
with torch.no_grad():
    for x, y in val_ld:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.amp.autocast('cuda'):
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
        c += (logits.argmax(1) == y).sum().item()
        t += len(y)
clean_acc = c / t
print(f"[V5Eval] Clean accuracy: {clean_acc:.4f}")

# Load GTSRB-C index
with open(os.path.join(GTSRB_C_DIR, 'index.json')) as f:
    gtsrb_c_index = json.load(f)
index_lookup = defaultdict(lambda: defaultdict(list))
for entry in gtsrb_c_index:
    index_lookup[entry['corruption_type']][entry['severity']].append(
        (entry['path'], entry['label']))

def eval_accuracy(items, oracle_type=None, oracle_sev=None):
    correct = total = 0
    for i in range(0, len(items), 256):
        batch = items[i:i+256]
        imgs, labels = [], []
        for path, lbl in batch:
            try: imgs.append(TF(Image.open(path).convert('RGB')))
            except: imgs.append(torch.zeros(3, 64, 64))
            labels.append(lbl)
        x = torch.stack(imgs).to(DEVICE)
        y = torch.tensor(labels).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast('cuda'):
            if oracle_type is not None:
                ot = torch.tensor([oracle_type]*len(imgs)).to(DEVICE)
                os_ = torch.tensor([float(oracle_sev)]*len(imgs), dtype=torch.float32).to(DEVICE)
                out = model(x, oracle_deg_type=ot, oracle_sev=os_)
            else:
                out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
        correct += (logits.argmax(1) == y).sum().item()
        total += len(labels)
    return correct / max(total, 1)

# mCE evaluation
print("\n[V5Eval] Running GTSRB-C mCE (15 types x 5 severities)...")
per_type_sev = {}
for ct in CORRUPTION_TYPES:
    per_type_sev[ct] = {}
    for sv in SEVERITIES:
        items = index_lookup[ct][sv]
        if not items:
            continue
        per_type_sev[ct][sv] = eval_accuracy(items)
    errs = [1 - per_type_sev[ct][sv] for sv in SEVERITIES if sv in per_type_sev[ct]]
    print(f"  {ct:<22}: mean_err={np.mean(errs):.4f}  accs=[{','.join(f'{per_type_sev[ct].get(sv,0):.3f}' for sv in SEVERITIES)}]")

# Load baseline_clean errors for normalization
with open('results/raw/v3_full_results.json') as f:
    full_results = json.load(f)
baseline_pts = full_results.get('gtsrb_c_per_type_sev', {}).get('baseline_clean', {})
CE_vals = []
for ct in CORRUPTION_TYPES:
    bc_errs = [1 - float(baseline_pts.get(ct, {}).get(str(sv),
               baseline_pts.get(ct, {}).get(sv, 0))) for sv in SEVERITIES]
    bc_mean = np.mean(bc_errs)
    if bc_mean < 1e-6:
        continue
    m_errs = [1 - per_type_sev.get(ct, {}).get(sv, 0) for sv in SEVERITIES]
    CE_vals.append(np.mean(m_errs) / bc_mean)
mCE = float(np.mean(CE_vals)) if CE_vals else None
augmix_mCE = full_results.get('mCE', {}).get('baseline_augmix', 0.6584)
print(f"\n[V5Eval] dccr_v5_final mCE = {mCE:.4f}  (gap vs AugMix: {augmix_mCE - mCE:+.4f})")

# DCM per-type accuracy
print("\n[V5Eval] DCM per-type accuracy...")
dcm_correct = dcm_total = 0
dcm_per_type = {}
for ct in CORRUPTION_TYPES:
    ct_idx = CORRUPTION_TYPES.index(ct)
    c_corr = c_tot = 0
    for sv in SEVERITIES:
        items = index_lookup[ct][sv]
        for i in range(0, len(items), 256):
            batch = items[i:i+256]
            imgs = []
            for path, _ in batch:
                try: imgs.append(TF(Image.open(path).convert('RGB')))
                except: imgs.append(torch.zeros(3, 64, 64))
            x = torch.stack(imgs).to(DEVICE)
            with torch.no_grad(), torch.amp.autocast('cuda'):
                _, type_logits, _, _ = model(x)
            preds = type_logits.argmax(1)
            c_corr += (preds == ct_idx).sum().item()
            c_tot += len(imgs)
            dcm_correct += (preds == ct_idx).sum().item()
            dcm_total += len(imgs)
    dcm_per_type[ct] = c_corr / max(c_tot, 1)
    marker = ' ← TARGET' if ct in ['fog', 'glass_blur'] else ''
    print(f"  {ct:<22}: {dcm_per_type[ct]:.3f}{marker}")
overall_dcm = dcm_correct / max(dcm_total, 1)
print(f"\n[V5Eval] Overall DCM: {overall_dcm:.4f}  (prev: 0.7736)")
print(f"[V5Eval] fog: {dcm_per_type['fog']:.3f}  glass_blur: {dcm_per_type['glass_blur']:.3f}  (prev: 0.144, 0.138)")

# Oracle evaluation
print("\n[V5Eval] Oracle evaluation...")
oracle_CE_vals = []
baseline_errs_dict = {}
for ct in CORRUPTION_TYPES:
    bc_errs = [1 - float(baseline_pts.get(ct, {}).get(str(sv),
               baseline_pts.get(ct, {}).get(sv, 0))) for sv in SEVERITIES]
    baseline_errs_dict[ct] = np.mean(bc_errs)

for ct in CORRUPTION_TYPES:
    ct_idx = CORRUPTION_TYPES.index(ct)
    o_errs = []
    for sv in SEVERITIES:
        items = index_lookup[ct][sv]
        if not items: continue
        acc = eval_accuracy(items, oracle_type=ct_idx, oracle_sev=sv)
        o_errs.append(1 - acc)
    if o_errs and baseline_errs_dict.get(ct, 0) > 1e-6:
        oracle_CE_vals.append(np.mean(o_errs) / baseline_errs_dict[ct])

oracle_mCE = float(np.mean(oracle_CE_vals)) if oracle_CE_vals else None
oracle_gap = oracle_mCE - mCE if oracle_mCE and mCE else None
print(f"[V5Eval] Oracle mCE:    {oracle_mCE:.4f}")
print(f"[V5Eval] Estimated mCE: {mCE:.4f}")
print(f"[V5Eval] Oracle gap (oracle - estimated): {oracle_gap:+.4f}")
if oracle_gap is not None:
    if oracle_gap < -0.01:
        print(f"  *** FiLM IS using d: oracle better by {-oracle_gap:.4f} ***")
    elif oracle_gap > 0.01:
        print(f"  FiLM not fully using d (oracle worse by {oracle_gap:.4f})")
    else:
        print(f"  Marginal conditioning ({oracle_gap:.4f})")

# Patch full_results
full_results['clean_accuracy']['dccr_v5_final'] = float(clean_acc)
full_results['mCE']['dccr_v5_final'] = float(mCE) if mCE else None
full_results['dcm_per_type'] = dcm_per_type  # update with new values
full_results['dcm_type_acc'] = float(overall_dcm)
if 'gtsrb_c_per_type_sev' not in full_results:
    full_results['gtsrb_c_per_type_sev'] = {}
full_results['gtsrb_c_per_type_sev']['dccr_v5_final'] = {
    ct: {str(sv): float(per_type_sev.get(ct, {}).get(sv, 0)) for sv in SEVERITIES}
    for ct in CORRUPTION_TYPES
}
# Update oracle fields
if oracle_mCE is not None:
    full_results['oracle_mCE'] = float(oracle_mCE)
    full_results['oracle_gap'] = float(oracle_gap) if oracle_gap else None

with open('results/raw/v3_full_results.json', 'w') as f:
    json.dump(full_results, f, indent=2)
print("\n[V5Eval] Patched results/raw/v3_full_results.json")

# Rebuild result files
NAME_MAP = {
    'baseline_clean': 'baseline_clean', 'baseline_augmix': 'baseline_augmix',
    'se_resnet50_augmix': 'se_resnet50_augmix',
    'dccr_final_proposed': 'dccr_proposed',
    'dccr_no_dcm_ablation': 'dccr_no_dcm',
    'dccr_no_film_fix': 'dccr_no_dcl',
    'dccr_stage2_only': 'dccr_stage2_only',
    'dccr_stage3_only': 'dccr_stage3_only',
    'dccr_v5_final': 'dccr_v5_final',
}
mCE_data = full_results['mCE']
clean_data = full_results['clean_accuracy']
pts_all = full_results.get('gtsrb_c_per_type_sev', {})

gtsrb_c = {}
for new_name, leg_name in NAME_MAP.items():
    mce_val = mCE_data.get(new_name)
    accs_raw = pts_all.get(new_name, {})
    accs = {}
    worst = 1.0
    for ct in CORRUPTION_TYPES:
        ct_data = accs_raw.get(ct, {})
        accs[ct] = {}
        for sv in SEVERITIES:
            v = ct_data.get(str(sv), ct_data.get(sv))
            if v is not None:
                accs[ct][str(sv)] = float(v)
                if float(v) < worst:
                    worst = float(v)
    gtsrb_c[leg_name] = {
        'mCE': float(mce_val) if mce_val is not None else float('nan'),
        'worst_case_acc': worst if accs else float('nan'),
        'accs': accs
    }

clean_out = {leg: {'top1': float(clean_data[new])} for new, leg in NAME_MAP.items() if new in clean_data}
oracle_out = {
    'mCE': float(oracle_mCE) if oracle_mCE else float('nan'),
    'estimated_mCE': float(mCE) if mCE else float('nan'),
    'gap': float(oracle_gap) if oracle_gap else float('nan'),
}
dcm_out = {
    'type_classification_acc': float(overall_dcm),
    'overall': float(overall_dcm),
    'per_type': {ct: float(v) for ct, v in dcm_per_type.items()}
}

import os
os.makedirs('results/raw', exist_ok=True)
for fname, data in [('gtsrb_c_results.json', gtsrb_c), ('clean_results.json', clean_out),
                     ('oracle_results.json', oracle_out), ('dcm_accuracy.json', dcm_out)]:
    with open(f'results/raw/{fname}', 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved: results/raw/{fname}")

# Rebuild visualizations
print("\n[V5Eval] Regenerating figures and tables...")
import subprocess
r = subprocess.run(['venv/bin/python3', 'src/visualize.py', '--run', 'all'],
                   capture_output=True, text=True)
print(r.stdout[-1000:] if len(r.stdout) > 1000 else r.stdout)
if r.returncode != 0:
    print("  visualize.py STDERR:", r.stderr[-500:])

r2 = subprocess.run(['venv/bin/python3', 'src/plot_dcm_accuracy.py'],
                    capture_output=True, text=True)
print(r2.stdout)

r3 = subprocess.run(['venv/bin/python3', 'src/compile_paper_package.py'],
                    capture_output=True, text=True)
print(r3.stdout[-2000:] if len(r3.stdout) > 2000 else r3.stdout)

# Final summary
print("\n" + "="*65)
print("=== FINAL PROJECT STATUS (v5) ===")
print("="*65)
print(f"  dccr_v5_final clean acc:  {clean_acc:.4f}")
print(f"  dccr_v5_final mCE:        {mCE:.4f}")
print(f"  baseline_augmix mCE:      {augmix_mCE:.4f}")
print(f"  mCE gap vs AugMix:        {augmix_mCE - mCE:+.4f}")
print(f"  Oracle mCE:               {oracle_mCE:.4f}")
print(f"  Oracle gap:               {oracle_gap:+.4f}  ({'CONDITIONING WORKS' if oracle_gap < -0.01 else 'weak/no conditioning'})")
print(f"  DCM overall:              {overall_dcm:.4f}")
print(f"  DCM fog:                  {dcm_per_type['fog']:.4f}  (was 0.144)")
print(f"  DCM glass_blur:           {dcm_per_type['glass_blur']:.4f}  (was 0.138)")
print()
gap = augmix_mCE - mCE
if gap >= 0.08 and overall_dcm > 0.40:
    verdict = "*** FULL GO ***"
elif gap >= 0.05:
    verdict = "** CONDITIONAL GO **"
else:
    verdict = "NO-GO"
print(f"  VERDICT: {verdict}")
print("="*65)

# Update GO_NOGO_FINAL.txt
go_nogo_path = 'paper_package/GO_NOGO_FINAL.txt'
with open(go_nogo_path, 'a') as f:
    f.write(f"""
================================================================================
v5 UPDATE (dccr_v5_final: corrected DCM + 5-epoch finetune)
================================================================================
  Clean accuracy:          {clean_acc:.4f}
  mCE:                     {mCE:.4f}  (gap vs AugMix: {augmix_mCE - mCE:+.4f})
  Oracle mCE:              {oracle_mCE:.4f}
  Oracle gap:              {oracle_gap:+.4f}  ({'CONDITIONING WORKS' if oracle_gap and oracle_gap < -0.01 else 'weak/marginal'})
  DCM overall:             {overall_dcm:.4f}
  DCM fog:                 {dcm_per_type['fog']:.4f}  (was 0.144 in v4)
  DCM glass_blur:          {dcm_per_type['glass_blur']:.4f}  (was 0.138 in v4)

  VERDICT: {verdict}
================================================================================
""")
print(f"[V5Eval] Appended v5 update to {go_nogo_path}")
print("[V5Eval] COMPLETE")
